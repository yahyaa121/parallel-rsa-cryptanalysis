#ifndef RSA_OPENSSL_H
#define RSA_OPENSSL_H

#include <stdint.h>
#include <openssl/bn.h>

/*
 * The public key contains only values that may be shared:
 *   N = p * q
 *   e = public exponent
 */
typedef struct {
    BIGNUM *n;
    BIGNUM *e;
} RSAPublicKey;

/*
 * The private key contains the factors and values needed for decryption.
 * Keep this structure separate from RSAPublicKey so the attack code can
 * receive only N and e.
 */
typedef struct {
    BIGNUM *p;
    BIGNUM *q;
    BIGNUM *phi;
    BIGNUM *d;
} RSAPrivateKey;

/* Allocate and release the BIGNUM fields used by each key structure. */
int rsa_public_key_init(RSAPublicKey *public_key);
int rsa_private_key_init(RSAPrivateKey *private_key);
void rsa_public_key_clear(RSAPublicKey *public_key);
void rsa_private_key_clear(RSAPrivateKey *private_key);

/*
 * Generate an intentionally weak RSA key for this academic experiment.
 *
 * prime_bits:   size of the first prime (recommended: 31)
 * minimum_gap:  minimum even distance between p and q (must be > 0)
 *
 * Both primes are kept at no more than 32 bits so N fits in uint64_t,
 * which is the input size supported by our current MPI/CUDA Fermat code.
 */
int rsa_generate_weak_key(
    RSAPublicKey *public_key,
    RSAPrivateKey *private_key,
    int prime_bits,
    uint32_t minimum_gap,
    BN_CTX *ctx
);

/* Textbook RSA operations used for the academic demonstration. */
int rsa_encrypt(
    const RSAPublicKey *public_key,
    const BIGNUM *message,
    BIGNUM *ciphertext,
    BN_CTX *ctx
);

int rsa_decrypt(
    const RSAPublicKey *public_key,
    const RSAPrivateKey *private_key,
    const BIGNUM *ciphertext,
    BIGNUM *message,
    BN_CTX *ctx
);

/*
 * Reconstruct phi(N) and d from factors found by Fermat factorization.
 * The function verifies that p_found * q_found equals the public modulus.
 */
int rsa_recover_private_key(
    const RSAPublicKey *public_key,
    const BIGNUM *p_found,
    const BIGNUM *q_found,
    RSAPrivateKey *recovered_key,
    BN_CTX *ctx
);

/* Safe conversions between OpenSSL BIGNUM and unsigned 64-bit integers. */
int rsa_bn_to_u64(const BIGNUM *number, uint64_t *value);
int rsa_u64_to_bn(uint64_t value, BIGNUM *number);

#endif /* RSA_OPENSSL_H */
