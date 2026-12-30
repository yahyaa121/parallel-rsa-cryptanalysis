#ifndef FERMAT_H
#define FERMAT_H

#include <stdint.h>
#include <limits.h>

/* Make the small arithmetic helpers callable from both C and CUDA code. */
#ifdef __CUDACC__
#define FERMAT_HOST_DEVICE __host__ __device__
#else
#define FERMAT_HOST_DEVICE
#endif

typedef enum {
    FERMAT_ERROR = -1,
    FERMAT_NOT_FOUND = 0,
    FERMAT_FOUND = 1
} FermatStatus;

typedef struct {
    uint64_t p;
    uint64_t q;
    uint64_t x;
    uint64_t y;
    uint64_t candidate_offset;
} FermatResult;

/*
 * Integer square root using the restoring algorithm.
 * The function returns floor(sqrt(value)) without floating-point rounding.
 */
FERMAT_HOST_DEVICE static inline uint64_t fermat_floor_sqrt(uint64_t value)
{
    uint64_t remainder = value;
    uint64_t root = 0;
    uint64_t bit = UINT64_C(1) << 62;

    /* Start at the highest power of four that fits in uint64_t. */
    while (bit > remainder) {
        bit >>= 2;
    }

    while (bit != 0) {
        if (remainder >= root + bit) {
            remainder -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }

    return root;
}

/* Return 1 for a perfect square and optionally provide its exact root. */
FERMAT_HOST_DEVICE static inline int fermat_is_perfect_square(
    uint64_t value,
    uint64_t *root_out)
{
    uint64_t root = fermat_floor_sqrt(value);

    if (root_out != 0) {
        *root_out = root;
    }

    /* floor(sqrt(UINT64_MAX)) is UINT32_MAX, so this multiplication fits. */
    return root * root == value;
}

/* Calculate ceil(sqrt(value)) exactly. */
FERMAT_HOST_DEVICE static inline uint64_t fermat_ceil_sqrt(uint64_t value)
{
    uint64_t root = fermat_floor_sqrt(value);

    if (root * root != value) {
        ++root;
    }

    return root;
}

/* Check p*q == n using division, without overflowing p*q. */
FERMAT_HOST_DEVICE static inline int fermat_validate_factors(
    uint64_t n,
    uint64_t p,
    uint64_t q)
{
    if (p <= 1 || q <= 1 || q == 0) {
        return 0;
    }

    return (n % q == 0 && n / q == p);
}

#endif /* FERMAT_H */
