#include "rsa_openssl.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_decimal_bn(const char *text, BIGNUM *destination)
{
    BIGNUM *temporary = NULL;
    size_t length;
    size_t index;
    int parsed_digits;
    int success = 0;

    if (text == NULL || destination == NULL || text[0] == '\0') {
        return 0;
    }

    length = strlen(text);
    for (index = 0; index < length; ++index) {
        if (!isdigit((unsigned char)text[index])) {
            return 0;
        }
    }

    parsed_digits = BN_dec2bn(&temporary, text);
    if (parsed_digits <= 0 || (size_t)parsed_digits != length) {
        goto cleanup;
    }

    if (BN_copy(destination, temporary) != NULL) {
        success = 1;
    }

cleanup:
    BN_clear_free(temporary);
    return success;
}

static int print_bn(const char *label, const BIGNUM *number)
{
    char *decimal;

    if (label == NULL || number == NULL) {
        return 0;
    }

    decimal = BN_bn2dec(number);
    if (decimal == NULL) {
        return 0;
    }

    printf("%s=%s\n", label, decimal);
    OPENSSL_free(decimal);
    return 1;
}

static void print_usage(const char *program)
{
    fprintf(stderr,
            "Usage:\n"
            "  %s generate\n"
            "  %s recover <N> <e> <ciphertext> <expected_message> <p> <q>\n",
            program, program);
}

static int generate_public_data(void)
{
    RSAPublicKey public_key = {0};
    RSAPrivateKey generated_private_key = {0};
    BN_CTX *ctx = NULL;
    BIGNUM *message = NULL;
    BIGNUM *ciphertext = NULL;
    int return_code = 1;

    if (!rsa_public_key_init(&public_key) ||
        !rsa_private_key_init(&generated_private_key)) {
        fprintf(stderr, "ERROR=RSA key structure allocation failed\n");
        goto cleanup;
    }

    ctx = BN_CTX_new();
    message = BN_new();
    ciphertext = BN_new();
    if (ctx == NULL || message == NULL || ciphertext == NULL) {
        fprintf(stderr, "ERROR=OpenSSL allocation failed\n");
        goto cleanup;
    }

    /* 24-bit primes keep N inside the Fermat implementations' uint64 range. */
    if (!rsa_generate_weak_key(
            &public_key, &generated_private_key, 24, 2, ctx)) {
        fprintf(stderr, "ERROR=weak educational RSA key generation failed\n");
        goto cleanup;
    }

    /* A fixed message makes the recovery test reproducible at the plaintext layer. */
    if (!BN_set_word(message, 0x12345UL) ||
        !rsa_encrypt(&public_key, message, ciphertext, ctx)) {
        fprintf(stderr, "ERROR=RSA encryption failed\n");
        goto cleanup;
    }

    printf("STATUS=OK\n");
    if (!print_bn("N", public_key.n) ||
        !print_bn("E", public_key.e) ||
        !print_bn("MESSAGE", message) ||
        !print_bn("CIPHERTEXT", ciphertext)) {
        fprintf(stderr, "ERROR=failed to serialize RSA public data\n");
        goto cleanup;
    }

    return_code = 0;

cleanup:
    BN_clear_free(message);
    BN_clear_free(ciphertext);
    BN_CTX_free(ctx);
    rsa_private_key_clear(&generated_private_key);
    rsa_public_key_clear(&public_key);
    return return_code;
}

static int recover_and_decrypt(
    const char *n_text,
    const char *e_text,
    const char *ciphertext_text,
    const char *expected_message_text,
    const char *p_text,
    const char *q_text)
{
    RSAPublicKey public_key = {0};
    RSAPrivateKey recovered_private_key = {0};
    BN_CTX *ctx = NULL;
    BIGNUM *ciphertext = NULL;
    BIGNUM *expected_message = NULL;
    BIGNUM *recovered_message = NULL;
    int return_code = 1;

    if (!rsa_public_key_init(&public_key) ||
        !rsa_private_key_init(&recovered_private_key)) {
        fprintf(stderr, "ERROR=RSA key structure allocation failed\n");
        goto cleanup;
    }

    ctx = BN_CTX_new();
    ciphertext = BN_new();
    expected_message = BN_new();
    recovered_message = BN_new();
    if (ctx == NULL || ciphertext == NULL || expected_message == NULL ||
        recovered_message == NULL) {
        fprintf(stderr, "ERROR=OpenSSL allocation failed\n");
        goto cleanup;
    }

    if (!parse_decimal_bn(n_text, public_key.n) ||
        !parse_decimal_bn(e_text, public_key.e) ||
        !parse_decimal_bn(ciphertext_text, ciphertext) ||
        !parse_decimal_bn(expected_message_text, expected_message) ||
        !parse_decimal_bn(p_text, recovered_private_key.p) ||
        !parse_decimal_bn(q_text, recovered_private_key.q)) {
        fprintf(stderr, "ERROR=all RSA values must be unsigned decimal integers\n");
        goto cleanup;
    }

    /* This validates primality, p*q=N, phi(N), and d=e^(-1) mod phi(N). */
    if (!rsa_recover_private_key(
            &public_key,
            recovered_private_key.p,
            recovered_private_key.q,
            &recovered_private_key,
            ctx)) {
        fprintf(stderr, "PRIVATE_KEY_RECOVERY=FAIL\n");
        goto cleanup;
    }

    printf("FACTORS_AND_PRIVATE_KEY=PASS\n");
    if (!print_bn("PHI_N", recovered_private_key.phi) ||
        !print_bn("PRIVATE_EXPONENT_D", recovered_private_key.d)) {
        fprintf(stderr, "ERROR=failed to serialize recovered RSA values\n");
        goto cleanup;
    }

    if (!rsa_decrypt(
            &public_key,
            &recovered_private_key,
            ciphertext,
            recovered_message,
            ctx)) {
        fprintf(stderr, "ERROR=RSA decryption failed\n");
        goto cleanup;
    }

    if (!print_bn("EXPECTED_MESSAGE", expected_message) ||
        !print_bn("RECOVERED_MESSAGE", recovered_message)) {
        fprintf(stderr, "ERROR=failed to serialize message values\n");
        goto cleanup;
    }

    if (BN_cmp(expected_message, recovered_message) != 0) {
        printf("DECRYPTION_MATCH=FAIL\n");
        return_code = 4;
        goto cleanup;
    }

    printf("DECRYPTION_MATCH=PASS\n");
    return_code = 0;

cleanup:
    BN_clear_free(ciphertext);
    BN_clear_free(expected_message);
    BN_clear_free(recovered_message);
    BN_CTX_free(ctx);
    rsa_private_key_clear(&recovered_private_key);
    rsa_public_key_clear(&public_key);
    return return_code;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "generate") == 0) {
        return generate_public_data();
    }

    if (argc == 8 && strcmp(argv[1], "recover") == 0) {
        return recover_and_decrypt(
            argv[2], argv[3], argv[4], argv[5], argv[6], argv[7]);
    }

    print_usage(argv[0]);
    return 2;
}
