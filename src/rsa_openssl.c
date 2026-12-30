#include "rsa_openssl.h"

#include <limits.h>
#include <stddef.h>

/* RSA uses 65537 as a common public exponent. */
#define RSA_PUBLIC_EXPONENT 65537UL

/* The Fermat implementations in this project currently use uint64_t. */
#define MAX_FACTOR_BITS 32

/*
 * Calculate:
 *   phi(N) = (p - 1) * (q - 1)
 *   d      = e^(-1) mod phi(N)
 *
 * This helper does not test whether p and q are prime. Callers must do that
 * before using it when the factors come from an external source.
 */
static int calculate_phi_and_private_exponent(
    const BIGNUM *p,
    const BIGNUM *q,
    const BIGNUM *e,
    BIGNUM *phi,
    BIGNUM *d,
    BN_CTX *ctx
)
{
    BIGNUM *p_minus_one = NULL;
    BIGNUM *q_minus_one = NULL;
    BIGNUM *gcd = NULL;
    int success = 0;

    p_minus_one = BN_dup(p);
    q_minus_one = BN_dup(q);
    gcd = BN_new();

    if (p_minus_one == NULL || q_minus_one == NULL || gcd == NULL) {
        goto cleanup;
    }

    /* Calculate p - 1 and q - 1. */
    if (!BN_sub_word(p_minus_one, 1) || !BN_sub_word(q_minus_one, 1)) {
        goto cleanup;
    }

    /* Calculate Euler's totient: phi(N) = (p - 1) * (q - 1). */
    if (!BN_mul(phi, p_minus_one, q_minus_one, ctx)) {
        goto cleanup;
    }

    /* RSA requires e and phi(N) to be coprime. */
    if (!BN_gcd(gcd, e, phi, ctx) || !BN_is_one(gcd)) {
        goto cleanup;
    }

    /* Calculate the modular inverse: d = e^(-1) mod phi(N). */
    if (BN_mod_inverse(d, e, phi, ctx) == NULL) {
        goto cleanup;
    }

    success = 1;

cleanup:
    BN_free(p_minus_one);
    BN_free(q_minus_one);
    BN_free(gcd);
    return success;
}

int rsa_public_key_init(RSAPublicKey *public_key)
{
    if (public_key == NULL) {
        return 0;
    }

    public_key->n = NULL;
    public_key->e = NULL;

    public_key->n = BN_new();
    public_key->e = BN_new();

    if (public_key->n == NULL || public_key->e == NULL) {
        rsa_public_key_clear(public_key);
        return 0;
    }

    return 1;
}

int rsa_private_key_init(RSAPrivateKey *private_key)
{
    if (private_key == NULL) {
        return 0;
    }

    private_key->p = NULL;
    private_key->q = NULL;
    private_key->phi = NULL;
    private_key->d = NULL;

    private_key->p = BN_new();
    private_key->q = BN_new();
    private_key->phi = BN_new();
    private_key->d = BN_new();

    if (private_key->p == NULL || private_key->q == NULL ||
        private_key->phi == NULL || private_key->d == NULL) {
        rsa_private_key_clear(private_key);
        return 0;
    }

    return 1;
}

void rsa_public_key_clear(RSAPublicKey *public_key)
{
    if (public_key == NULL) {
        return;
    }

    BN_free(public_key->n);
    BN_free(public_key->e);

    public_key->n = NULL;
    public_key->e = NULL;
}

void rsa_private_key_clear(RSAPrivateKey *private_key)
{
    if (private_key == NULL) {
        return;
    }

    /* Clear sensitive values before releasing their memory. */
    BN_clear_free(private_key->p);
    BN_clear_free(private_key->q);
    BN_clear_free(private_key->phi);
    BN_clear_free(private_key->d);

    private_key->p = NULL;
    private_key->q = NULL;
    private_key->phi = NULL;
    private_key->d = NULL;
}

int rsa_generate_weak_key(
    RSAPublicKey *public_key,
    RSAPrivateKey *private_key,
    int prime_bits,
    uint32_t minimum_gap,
    BN_CTX *ctx
)
{
    unsigned int prime_attempt;
    unsigned int candidate_attempt;

    if (public_key == NULL || private_key == NULL || ctx == NULL ||
        public_key->n == NULL || public_key->e == NULL ||
        private_key->p == NULL || private_key->q == NULL ||
        private_key->phi == NULL || private_key->d == NULL) {
        return 0;
    }

    /*
     * Two factors of at most 32 bits produce a modulus that fits in
     * uint64_t. The gap must be even so that an odd p produces an odd q.
     */
    if (prime_bits < 16 || prime_bits > MAX_FACTOR_BITS ||
        minimum_gap == 0 || (minimum_gap % 2U) != 0U) {
        return 0;
    }

    if (!BN_set_word(public_key->e, RSA_PUBLIC_EXPONENT)) {
        return 0;
    }

    /* Try a new p if the q search would exceed the 32-bit limit. */
    for (prime_attempt = 0; prime_attempt < 100; ++prime_attempt) {
        if (!BN_generate_prime_ex(private_key->p, prime_bits, 0,
                                  NULL, NULL, NULL)) {
            return 0;
        }

        /* Start looking for q at p + minimum_gap. */
        if (!BN_copy(private_key->q, private_key->p) ||
            !BN_add_word(private_key->q, (BN_ULONG)minimum_gap)) {
            return 0;
        }

        for (candidate_attempt = 0;
             candidate_attempt < 100000;
             ++candidate_attempt) {
            int prime_status;

            /* Keep q within 32 bits so the factorization input stays uint64_t. */
            if (BN_num_bits(private_key->q) > MAX_FACTOR_BITS) {
                break;
            }

            prime_status = BN_check_prime(private_key->q, ctx, NULL);
            if (prime_status < 0) {
                return 0;
            }

            if (prime_status == 1) {
                /* q is prime. Check that the public exponent is valid. */
                if (calculate_phi_and_private_exponent(
                        private_key->p,
                        private_key->q,
                        public_key->e,
                        private_key->phi,
                        private_key->d,
                        ctx)) {
                    /* N = p * q. */
                    if (!BN_mul(public_key->n, private_key->p,
                                private_key->q, ctx)) {
                        return 0;
                    }

                    return BN_num_bits(public_key->n) <= 64;
                }
            }

            /* Both p and q are odd, so test the next odd candidate. */
            if (!BN_add_word(private_key->q, 2)) {
                return 0;
            }
        }
    }

    return 0;
}

int rsa_encrypt(
    const RSAPublicKey *public_key,
    const BIGNUM *message,
    BIGNUM *ciphertext,
    BN_CTX *ctx
)
{
    if (public_key == NULL || message == NULL || ciphertext == NULL ||
        ctx == NULL || public_key->n == NULL || public_key->e == NULL) {
        return 0;
    }

    /* Textbook RSA requires the message integer to be in [0, N - 1]. */
    if (BN_is_negative(message) || BN_cmp(message, public_key->n) >= 0) {
        return 0;
    }

    return BN_mod_exp(ciphertext, message, public_key->e,
                      public_key->n, ctx);
}

int rsa_decrypt(
    const RSAPublicKey *public_key,
    const RSAPrivateKey *private_key,
    const BIGNUM *ciphertext,
    BIGNUM *message,
    BN_CTX *ctx
)
{
    if (public_key == NULL || private_key == NULL || ciphertext == NULL ||
        message == NULL || ctx == NULL || public_key->n == NULL ||
        private_key->d == NULL) {
        return 0;
    }

    /* The ciphertext must also be in [0, N - 1]. */
    if (BN_is_negative(ciphertext) || BN_cmp(ciphertext, public_key->n) >= 0) {
        return 0;
    }

    return BN_mod_exp(message, ciphertext, private_key->d,
                      public_key->n, ctx);
}

int rsa_recover_private_key(
    const RSAPublicKey *public_key,
    const BIGNUM *p_found,
    const BIGNUM *q_found,
    RSAPrivateKey *recovered_key,
    BN_CTX *ctx
)
{
    BIGNUM *calculated_n = NULL;
    int success = 0;

    if (public_key == NULL || p_found == NULL || q_found == NULL ||
        recovered_key == NULL || ctx == NULL || public_key->n == NULL ||
        public_key->e == NULL || recovered_key->p == NULL ||
        recovered_key->q == NULL || recovered_key->phi == NULL ||
        recovered_key->d == NULL) {
        return 0;
    }

    if (BN_is_negative(p_found) || BN_is_negative(q_found) ||
        BN_is_zero(p_found) || BN_is_zero(q_found) ||
        BN_cmp(p_found, q_found) == 0) {
        return 0;
    }

    /* Verify that the recovered values really are prime factors. */
    if (BN_check_prime(p_found, ctx, NULL) != 1 ||
        BN_check_prime(q_found, ctx, NULL) != 1) {
        return 0;
    }

    calculated_n = BN_new();
    if (calculated_n == NULL) {
        return 0;
    }

    /* Never reconstruct a private key from factors of a different modulus. */
    if (!BN_mul(calculated_n, p_found, q_found, ctx) ||
        BN_cmp(calculated_n, public_key->n) != 0) {
        goto cleanup;
    }

    if (!calculate_phi_and_private_exponent(
            p_found, q_found, public_key->e,
            recovered_key->phi, recovered_key->d, ctx)) {
        goto cleanup;
    }

    if (!BN_copy(recovered_key->p, p_found) ||
        !BN_copy(recovered_key->q, q_found)) {
        goto cleanup;
    }

    success = 1;

cleanup:
    BN_free(calculated_n);
    return success;
}

int rsa_bn_to_u64(const BIGNUM *number, uint64_t *value)
{
    unsigned char bytes[8];
    uint64_t result = 0;
    int i;

    if (number == NULL || value == NULL || BN_is_negative(number) ||
        BN_num_bits(number) > 64) {
        return 0;
    }

    /* BN_bn2binpad writes the number as an 8-byte, big-endian value. */
    if (BN_bn2binpad(number, bytes, (int)sizeof(bytes)) != (int)sizeof(bytes)) {
        return 0;
    }

    for (i = 0; i < (int)sizeof(bytes); ++i) {
        result = (result << 8) | (uint64_t)bytes[i];
    }

    *value = result;
    return 1;
}

int rsa_u64_to_bn(uint64_t value, BIGNUM *number)
{
    unsigned char bytes[8];
    int i;

    if (number == NULL) {
        return 0;
    }

    /* Convert the integer to an 8-byte, big-endian representation. */
    for (i = 7; i >= 0; --i) {
        bytes[i] = (unsigned char)(value & 0xFFU);
        value >>= 8;
    }

    return BN_bin2bn(bytes, (int)sizeof(bytes), number) != NULL;
}
