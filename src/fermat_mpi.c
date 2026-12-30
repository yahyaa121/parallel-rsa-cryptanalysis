#include "fermat.h"

#include <mpi.h>

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEFAULT_MAX_CANDIDATES UINT64_C(1000000)
#define DEFAULT_BATCH_SIZE UINT64_C(4096)
#define NO_CANDIDATE UINT64_MAX

/* Parse a positive decimal uint64_t value and reject signs or trailing text. */
static int parse_u64(const char *text, uint64_t *value_out)
{
    char *end = NULL;
    unsigned long long parsed;

    if (text == NULL || value_out == NULL || text[0] == '\0' ||
        text[0] == '-' || text[0] == '+') {
        return 0;
    }

    errno = 0;
    parsed = strtoull(text, &end, 10);

    if (errno == ERANGE || end == text || *end != '\0') {
        return 0;
    }

    *value_out = (uint64_t)parsed;
    return 1;
}

/*
 * Test one Fermat candidate x.
 *
 * If x^2 - n is a perfect square y^2, then:
 *     n = (x-y)(x+y)
 *
 * The multiplication x*x is guarded to avoid uint64_t overflow.
 */
static int fermat_test_candidate(
    uint64_t n,
    uint64_t x,
    uint64_t *p_out,
    uint64_t *q_out,
    uint64_t *y_out)
{
    uint64_t x_squared;
    uint64_t difference;
    uint64_t y;
    uint64_t p;
    uint64_t q;

    if (x == 0 || x > UINT64_MAX / x) {
        return 0;
    }

    x_squared = x * x;
    if (x_squared < n) {
        return 0;
    }

    difference = x_squared - n;
    if (!fermat_is_perfect_square(difference, &y)) {
        return 0;
    }

    if (y >= x || y > UINT64_MAX - x) {
        return 0;
    }

    p = x - y;
    q = x + y;

    /* Reject the trivial decomposition 1 * n (e.g. when n is prime). */
    if (!fermat_validate_factors(n, p, q)) {
        return 0;
    }

    *p_out = p;
    *q_out = q;
    *y_out = y;
    return 1;
}

static void print_usage(const char *program_name)
{
    fprintf(stderr,
            "Usage: %s <odd_N> [max_candidates] [batch_size]\n"
            "  odd_N          Odd modulus to factor (decimal, <= INT64_MAX)\n"
            "  max_candidates Total x candidates to inspect across all ranks\n"
            "  batch_size     Candidates per rank between MPI synchronizations\n"
            "Defaults: max_candidates=%" PRIu64 ", batch_size=%" PRIu64 "\n",
            program_name,
            DEFAULT_MAX_CANDIDATES,
            DEFAULT_BATCH_SIZE);
}

int main(int argc, char **argv)
{
    int rank = 0;
    int process_count = 1;
    int argument_error = 0;
    int found = 0;
    uint64_t n = 0;
    uint64_t max_candidates = DEFAULT_MAX_CANDIDATES;
    uint64_t batch_size = DEFAULT_BATCH_SIZE;
    uint64_t start_x = 0;
    uint64_t local_candidate_count;
    uint64_t maximum_local_count;
    uint64_t local_candidates_checked = 0;
    uint64_t total_candidates_checked = 0;
    uint64_t global_winner_offset = NO_CANDIDATE;
    uint64_t result_p = 0;
    uint64_t result_q = 0;
    uint64_t result_y = 0;
    double start_time;
    double local_elapsed;
    double local_sync_elapsed = 0.0;
    double elapsed_seconds = 0.0;
    double sync_elapsed_seconds = 0.0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &process_count);

    if (argc < 2 || argc > 4) {
        argument_error = 1;
    } else if (!parse_u64(argv[1], &n)) {
        argument_error = 1;
    }

    if (!argument_error && argc >= 3 &&
        (!parse_u64(argv[2], &max_candidates) || max_candidates == 0)) {
        argument_error = 1;
    }

    if (!argument_error && argc >= 4 &&
        (!parse_u64(argv[3], &batch_size) || batch_size == 0)) {
        argument_error = 1;
    }

    /* RSA moduli are odd and must be large enough to have non-trivial factors. */
    if (!argument_error &&
        (n < 9 || (n % 2) == 0 || n > (uint64_t)INT64_MAX)) {
        argument_error = 1;
    }

    if (argument_error) {
        if (rank == 0) {
            print_usage(argv[0]);
            fprintf(stderr, "Error: invalid arguments. N must be odd, >= 9, and <= INT64_MAX.\n");
        }
        MPI_Finalize();
        return 2;
    }

    start_x = fermat_ceil_sqrt(n);

    /*
     * Candidate offset k is assigned to rank (k % process_count).
     * Every rank therefore checks offsets k = rank, rank+P, rank+2P, ...
     * max_candidates is the global candidate budget, not a per-rank budget.
     */
    local_candidate_count = max_candidates / (uint64_t)process_count;
    if ((uint64_t)rank < max_candidates % (uint64_t)process_count) {
        ++local_candidate_count;
    }
    maximum_local_count = max_candidates / (uint64_t)process_count;
    if (max_candidates % (uint64_t)process_count != 0) {
        ++maximum_local_count;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    start_time = MPI_Wtime();

    /* Process candidate batches to avoid a collective for every x value. */
    for (uint64_t batch_start = 0;
         batch_start < maximum_local_count;) {
        uint64_t remaining = maximum_local_count - batch_start;
        uint64_t batch_length = remaining < batch_size ? remaining : batch_size;
        uint64_t batch_end = batch_start + batch_length;
        uint64_t batch_winner = NO_CANDIDATE;

        for (uint64_t local_index = batch_start;
             local_index < batch_end && local_index < local_candidate_count;
             ++local_index) {
            uint64_t offset;
            uint64_t x;
            uint64_t p;
            uint64_t q;
            uint64_t y;

            /* The global offset is local_index * P + rank. */
            if (local_index > (UINT64_MAX - (uint64_t)rank) /
                                  (uint64_t)process_count) {
                break;
            }
            offset = local_index * (uint64_t)process_count + (uint64_t)rank;

            if (offset >= max_candidates || offset > UINT64_MAX - start_x) {
                break;
            }

            x = start_x + offset;
            if (x == 0 || x > UINT64_MAX / x) {
                break;
            }
            ++local_candidates_checked;

            if (fermat_test_candidate(n, x, &p, &q, &y)) {
                batch_winner = offset;
                break;
            }

            /* No later candidate can be evaluated safely once x*x overflows. */
            if (x > UINT64_MAX / x) {
                break;
            }
        }

        /*
         * Measure the complete collective call: communication plus time spent
         * waiting for other ranks to reach the synchronization point.
         */
        {
            double sync_start = MPI_Wtime();

            /* All ranks choose the smallest successful global candidate offset. */
            MPI_Allreduce(&batch_winner,
                          &global_winner_offset,
                          1,
                          MPI_UINT64_T,
                          MPI_MIN,
                          MPI_COMM_WORLD);

            local_sync_elapsed += MPI_Wtime() - sync_start;
        }

        if (global_winner_offset != NO_CANDIDATE) {
            found = 1;
            break;
        }

        batch_start = batch_end;
    }

    local_elapsed = MPI_Wtime() - start_time;

    /* Report the slowest rank's search-loop time as the parallel wall time. */
    MPI_Reduce(&local_elapsed,
               &elapsed_seconds,
               1,
               MPI_DOUBLE,
               MPI_MAX,
               0,
               MPI_COMM_WORLD);

    /* Maximum cumulative time spent inside MPI_Allreduce calls on one rank. */
    MPI_Reduce(&local_sync_elapsed,
               &sync_elapsed_seconds,
               1,
               MPI_DOUBLE,
               MPI_MAX,
               0,
               MPI_COMM_WORLD);

    MPI_Reduce(&local_candidates_checked,
               &total_candidates_checked,
               1,
               MPI_UINT64_T,
               MPI_SUM,
               0,
               MPI_COMM_WORLD);

    if (found && rank == 0) {
        uint64_t winning_x;

        if (global_winner_offset > UINT64_MAX - start_x) {
            found = 0;
        } else {
            winning_x = start_x + global_winner_offset;
            found = fermat_test_candidate(n, winning_x,
                                          &result_p, &result_q, &result_y);
        }
    }

    /* Only rank 0 prints a human-readable table. Time is reported in ms. */
    if (rank == 0) {
        char value[64];
        double elapsed_ms = elapsed_seconds * 1000.0;
        double sync_elapsed_ms = sync_elapsed_seconds * 1000.0;

        printf("\nMPI Fermat Factorization Result\n");
        printf("+----------------------------------+--------------------------+\n");
        printf("| %-32s | %-24s |\n", "Metric", "Value");
        printf("+----------------------------------+--------------------------+\n");

        printf("| %-32s | %-24s |\n", "Status", found ? "FOUND" : "NOT FOUND");

        snprintf(value, sizeof(value), "%" PRIu64, n);
        printf("| %-32s | %-24s |\n", "Modulus (N)", value);

        if (found) {
            uint64_t result_x = start_x + global_winner_offset;

            snprintf(value, sizeof(value), "%" PRIu64, result_p);
            printf("| %-32s | %-24s |\n", "Factor p", value);
            snprintf(value, sizeof(value), "%" PRIu64, result_q);
            printf("| %-32s | %-24s |\n", "Factor q", value);
            snprintf(value, sizeof(value), "%" PRIu64, result_x);
            printf("| %-32s | %-24s |\n", "x", value);
            snprintf(value, sizeof(value), "%" PRIu64, result_y);
            printf("| %-32s | %-24s |\n", "y", value);
            snprintf(value, sizeof(value), "%" PRIu64, global_winner_offset);
            printf("| %-32s | %-24s |\n", "Candidate offset", value);
        } else {
            printf("| %-32s | %-24s |\n", "Factor p", "-");
            printf("| %-32s | %-24s |\n", "Factor q", "-");
            printf("| %-32s | %-24s |\n", "x", "-");
            printf("| %-32s | %-24s |\n", "y", "-");
            printf("| %-32s | %-24s |\n", "Candidate offset", "-");
        }

        snprintf(value, sizeof(value), "%d", process_count);
        printf("| %-32s | %-24s |\n", "MPI Processes", value);
        snprintf(value, sizeof(value), "%" PRIu64, total_candidates_checked);
        printf("| %-32s | %-24s |\n", "Candidates Checked", value);
        snprintf(value, sizeof(value), "%.6f", elapsed_ms);
        printf("| %-32s | %-24s |\n", "MPI Total Time (ms)", value);
        snprintf(value, sizeof(value), "%.6f", sync_elapsed_ms);
        printf("| %-32s | %-24s |\n", "MPI Synchronization Time (ms)", value);
        printf("+----------------------------------+--------------------------+\n");
        fflush(stdout);
    }

    MPI_Finalize();
    return 0;
}
