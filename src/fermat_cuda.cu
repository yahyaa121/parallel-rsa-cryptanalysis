#include "fermat.h"

#include <cuda_runtime.h>

#include <cerrno>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>

#define DEFAULT_MAX_CANDIDATES UINT64_C(1000000)
#define DEFAULT_THREADS_PER_BLOCK 256U
#define DEFAULT_BLOCKS_PER_SM 8U
#define CANDIDATE_POLL_INTERVAL 32U
#define NO_CANDIDATE ULLONG_MAX

using Clock = std::chrono::steady_clock;

/* Strictly parse an unsigned decimal integer (no signs or trailing text). */
static int parse_u64(const char *text, uint64_t *value_out)
{
    char *end = nullptr;
    unsigned long long parsed;

    if (text == nullptr || value_out == nullptr || text[0] == '\0') {
        return 0;
    }

    for (const unsigned char *cursor =
             reinterpret_cast<const unsigned char *>(text);
         *cursor != '\0'; ++cursor) {
        if (!std::isdigit(*cursor)) {
            return 0;
        }
    }

    errno = 0;
    parsed = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        return 0;
    }

    *value_out = static_cast<uint64_t>(parsed);
    return 1;
}

/*
 * Atomically publish the smallest successful candidate offset.
 * atomicCAS is used as a compare-and-swap loop implementing atomic minimum.
 */
__device__ static void publish_minimum(
    unsigned long long *winner,
    unsigned long long candidate_offset)
{
    unsigned long long observed = atomicCAS(
        winner, NO_CANDIDATE, NO_CANDIDATE);

    while (candidate_offset < observed) {
        const unsigned long long previous = atomicCAS(
            winner, observed, candidate_offset);
        if (previous == observed) {
            return;
        }
        observed = previous;
    }
}

/* Check one candidate using exact integer arithmetic shared with MPI. */
__device__ static int is_factor_candidate(uint64_t n, uint64_t x)
{
    uint64_t x_squared;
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

    if (!fermat_is_perfect_square(x_squared - n, &y)) {
        return 0;
    }

    if (y >= x || y > UINT64_MAX - x) {
        return 0;
    }

    p = x - y;
    q = x + y;
    return fermat_validate_factors(n, p, q);
}

/*
 * Each GPU thread checks offsets tid, tid + total_threads, ... .
 * All offsets in the budget are examined so that the smallest valid offset
 * is deterministic, independent of GPU thread scheduling order.
 */
__global__ static void fermat_search_kernel(
    uint64_t n,
    uint64_t start_x,
    uint64_t max_candidates,
    unsigned long long *winner,
    unsigned long long *checked_per_thread)
{
    const uint64_t tid =
        static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total_threads =
        static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint64_t checked = 0;

    uint64_t offset = tid;
    while (offset < max_candidates) {
        /* Poll the shared winner once per small batch, not for every candidate. */
        const unsigned long long best = atomicCAS(
            winner, NO_CANDIDATE, NO_CANDIDATE);
        if (offset >= best) {
            break;
        }

        for (unsigned int batch_index = 0;
             batch_index < CANDIDATE_POLL_INTERVAL && offset < max_candidates;
             ++batch_index) {
            uint64_t x;

            if (offset > UINT64_MAX - start_x) {
                offset = max_candidates;
                break;
            }

            x = start_x + offset;
            if (x == 0 || x > UINT64_MAX / x) {
                offset = max_candidates;
                break;
            }

            ++checked;
            if (is_factor_candidate(n, x)) {
                publish_minimum(winner, static_cast<unsigned long long>(offset));
            }

            if (offset > UINT64_MAX - total_threads) {
                offset = max_candidates;
                break;
            }
            offset += total_threads;
        }
    }

    checked_per_thread[tid] = static_cast<unsigned long long>(checked);
}

static int host_test_candidate(
    uint64_t n,
    uint64_t x,
    uint64_t *p_out,
    uint64_t *q_out,
    uint64_t *y_out)
{
    uint64_t x_squared;
    uint64_t y;
    uint64_t p;
    uint64_t q;

    if (x == 0 || x > UINT64_MAX / x) {
        return 0;
    }

    x_squared = x * x;
    if (x_squared < n || !fermat_is_perfect_square(x_squared - n, &y)) {
        return 0;
    }

    if (y >= x || y > UINT64_MAX - x) {
        return 0;
    }

    p = x - y;
    q = x + y;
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
    std::fprintf(
        stderr,
        "Usage: %s <odd_N> [max_candidates] [threads_per_block] [blocks]\n"
        "  odd_N             Odd modulus (decimal, 9 <= N <= INT64_MAX)\n"
        "  max_candidates    Number of candidate offsets to inspect\n"
        "  threads_per_block CUDA threads per block (default: %u)\n"
        "  blocks             Grid blocks; 0 = %u blocks per SM (default: 0)\n",
        program_name,
        DEFAULT_THREADS_PER_BLOCK,
        DEFAULT_BLOCKS_PER_SM);
}

static void print_table_row(const char *label, const char *value)
{
    std::printf("| %-34s | %-42s |\n", label, value);
}

static int execute_cuda_search(
    uint64_t n,
    uint64_t max_candidates,
    unsigned int threads_per_block,
    uint64_t requested_blocks,
    const cudaDeviceProp &properties)
{
    cudaError_t cuda_status;
    unsigned long long *device_winner = nullptr;
    unsigned long long *device_checked = nullptr;
    cudaEvent_t start_event = nullptr;
    cudaEvent_t stop_event = nullptr;
    std::vector<unsigned long long> host_checked;
    uint64_t start_x = fermat_ceil_sqrt(n);
    uint64_t grid_blocks = requested_blocks;
    uint64_t total_threads;
    unsigned long long winner_offset = NO_CANDIDATE;
    uint64_t candidates_checked = 0;
    uint64_t factor_p = 0;
    uint64_t factor_q = 0;
    uint64_t factor_y = 0;
    uint64_t factor_x = 0;
    int found = 0;
    int return_code = 1;
    float kernel_elapsed_ms = 0.0F;
    double host_wait_ms = 0.0;
    Clock::time_point wait_started;
    Clock::time_point wait_finished;
    char value[256];
    char capability[32];

    if (threads_per_block == 0 ||
        threads_per_block > static_cast<unsigned int>(properties.maxThreadsPerBlock)) {
        std::fprintf(stderr, "Error: threads_per_block exceeds the device limit.\n");
        return 2;
    }

    if (grid_blocks == 0) {
        grid_blocks = static_cast<uint64_t>(properties.multiProcessorCount) *
                      DEFAULT_BLOCKS_PER_SM;
    }
    if (grid_blocks == 0 ||
        grid_blocks > static_cast<uint64_t>(properties.maxGridSize[0])) {
        std::fprintf(stderr, "Error: invalid CUDA grid block count.\n");
        return 2;
    }

    if (grid_blocks > UINT64_MAX / threads_per_block) {
        std::fprintf(stderr, "Error: CUDA grid dimensions overflow.\n");
        return 2;
    }
    total_threads = grid_blocks * threads_per_block;
    if (total_threads > static_cast<uint64_t>(SIZE_MAX / sizeof(unsigned long long))) {
        std::fprintf(stderr, "Error: CUDA counter allocation is too large.\n");
        return 2;
    }

    try {
        host_checked.resize(static_cast<size_t>(total_threads));
    } catch (const std::bad_alloc &) {
        std::fprintf(stderr, "Error: unable to allocate host candidate counters.\n");
        return 1;
    }

    cuda_status = cudaMalloc(
        reinterpret_cast<void **>(&device_winner), sizeof(unsigned long long));
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error during cudaMalloc(winner): %s\n",
                     cudaGetErrorString(cuda_status));
        goto cleanup;
    }

    cuda_status = cudaMalloc(
        reinterpret_cast<void **>(&device_checked),
        static_cast<size_t>(total_threads) * sizeof(unsigned long long));
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error during cudaMalloc(counters): %s\n",
                     cudaGetErrorString(cuda_status));
        goto cleanup;
    }

    cuda_status = cudaMemset(device_winner, 0xFF, sizeof(unsigned long long));
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error during cudaMemset(winner): %s\n",
                     cudaGetErrorString(cuda_status));
        goto cleanup;
    }

    cuda_status = cudaEventCreate(&start_event);
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error during cudaEventCreate(start): %s\n",
                     cudaGetErrorString(cuda_status));
        goto cleanup;
    }
    cuda_status = cudaEventCreate(&stop_event);
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error during cudaEventCreate(stop): %s\n",
                     cudaGetErrorString(cuda_status));
        goto cleanup;
    }

    cuda_status = cudaEventRecord(start_event, 0);
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error during start event: %s\n",
                     cudaGetErrorString(cuda_status));
        goto cleanup;
    }

    fermat_search_kernel<<<static_cast<unsigned int>(grid_blocks),
                           threads_per_block>>>(
        n, start_x, max_candidates, device_winner, device_checked);

    cuda_status = cudaGetLastError();
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "CUDA kernel launch failed: %s\n",
                     cudaGetErrorString(cuda_status));
        goto cleanup;
    }

    cuda_status = cudaEventRecord(stop_event, 0);
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error during stop event: %s\n",
                     cudaGetErrorString(cuda_status));
        goto cleanup;
    }

    /* Host-side wait is reported separately; it is not device synchronization cost. */
    wait_started = Clock::now();
    cuda_status = cudaEventSynchronize(stop_event);
    wait_finished = Clock::now();
    host_wait_ms = std::chrono::duration<double, std::milli>(
        wait_finished - wait_started).count();
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "CUDA kernel execution failed: %s\n",
                     cudaGetErrorString(cuda_status));
        goto cleanup;
    }

    cuda_status = cudaEventElapsedTime(
        &kernel_elapsed_ms, start_event, stop_event);
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "CUDA event timing failed: %s\n",
                     cudaGetErrorString(cuda_status));
        goto cleanup;
    }

    cuda_status = cudaMemcpy(
        &winner_offset, device_winner, sizeof(unsigned long long),
        cudaMemcpyDeviceToHost);
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "CUDA winner copy failed: %s\n",
                     cudaGetErrorString(cuda_status));
        goto cleanup;
    }

    cuda_status = cudaMemcpy(
        host_checked.data(), device_checked,
        static_cast<size_t>(total_threads) * sizeof(unsigned long long),
        cudaMemcpyDeviceToHost);
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "CUDA counter copy failed: %s\n",
                     cudaGetErrorString(cuda_status));
        goto cleanup;
    }

    for (const unsigned long long thread_count : host_checked) {
        if (thread_count > UINT64_MAX - candidates_checked) {
            std::fprintf(stderr, "Error: candidate counter overflow.\n");
            goto cleanup;
        }
        candidates_checked += static_cast<uint64_t>(thread_count);
    }

    if (winner_offset != NO_CANDIDATE &&
        winner_offset <= UINT64_MAX - start_x) {
        factor_x = start_x + static_cast<uint64_t>(winner_offset);
        found = host_test_candidate(
            n, factor_x, &factor_p, &factor_q, &factor_y);
    }

    std::snprintf(capability, sizeof(capability), "%d.%d",
                  properties.major, properties.minor);

    std::printf("\nCUDA Fermat Factorization Result\n");
    std::printf("+------------------------------------+--------------------------------------------+\n");
    std::printf("| %-34s | %-42s |\n", "Metric", "Value");
    std::printf("+------------------------------------+--------------------------------------------+\n");
    print_table_row("Status", found ? "FOUND" : "NOT FOUND");

    std::snprintf(value, sizeof(value), "%llu",
                  static_cast<unsigned long long>(n));
    print_table_row("Modulus (N)", value);

    if (found) {
        std::snprintf(value, sizeof(value), "%llu",
                      static_cast<unsigned long long>(factor_p));
        print_table_row("Factor p", value);
        std::snprintf(value, sizeof(value), "%llu",
                      static_cast<unsigned long long>(factor_q));
        print_table_row("Factor q", value);
        std::snprintf(value, sizeof(value), "%llu",
                      static_cast<unsigned long long>(factor_x));
        print_table_row("x", value);
        std::snprintf(value, sizeof(value), "%llu",
                      static_cast<unsigned long long>(factor_y));
        print_table_row("y", value);
        std::snprintf(value, sizeof(value), "%llu", winner_offset);
        print_table_row("Candidate offset", value);
    } else {
        print_table_row("Factor p", "-");
        print_table_row("Factor q", "-");
        print_table_row("x", "-");
        print_table_row("y", "-");
        print_table_row("Candidate offset", "-");
    }

    print_table_row("CUDA Device", properties.name);
    print_table_row("Compute Capability", capability);
    std::snprintf(value, sizeof(value), "%d", properties.multiProcessorCount);
    print_table_row("SM Count", value);
    std::snprintf(value, sizeof(value), "%llu",
                  static_cast<unsigned long long>(grid_blocks));
    print_table_row("Grid Blocks", value);
    std::snprintf(value, sizeof(value), "%u", threads_per_block);
    print_table_row("Threads per Block", value);
    std::snprintf(value, sizeof(value), "%llu",
                  static_cast<unsigned long long>(total_threads));
    print_table_row("Total GPU Threads", value);
    std::snprintf(value, sizeof(value), "%d", properties.maxThreadsPerBlock);
    print_table_row("Max Threads per Block", value);
    std::snprintf(value, sizeof(value), "%llu",
                  static_cast<unsigned long long>(candidates_checked));
    print_table_row("Candidates Checked", value);
    std::snprintf(value, sizeof(value), "%.6f",
                  static_cast<double>(kernel_elapsed_ms));
    print_table_row("CUDA Kernel Time (ms)", value);
    std::snprintf(value, sizeof(value), "%.6f", host_wait_ms);
    print_table_row("Host Wait for Kernel (ms)", value);
    std::printf("+------------------------------------+--------------------------------------------+\n");
    std::fflush(stdout);
    return_code = 0;

cleanup:
    if (start_event != nullptr) {
        cudaEventDestroy(start_event);
    }
    if (stop_event != nullptr) {
        cudaEventDestroy(stop_event);
    }
    if (device_checked != nullptr) {
        cudaFree(device_checked);
    }
    if (device_winner != nullptr) {
        cudaFree(device_winner);
    }
    return return_code;
}

int main(int argc, char **argv)
{
    uint64_t n = 0;
    uint64_t max_candidates = DEFAULT_MAX_CANDIDATES;
    uint64_t parsed_threads = DEFAULT_THREADS_PER_BLOCK;
    uint64_t requested_blocks = 0;
    int device_count = 0;
    cudaDeviceProp properties{};
    cudaError_t cuda_status;

    if (argc < 2 || argc > 5 || !parse_u64(argv[1], &n)) {
        print_usage(argv[0]);
        std::fprintf(stderr, "Error: invalid arguments.\n");
        return 2;
    }
    if (argc >= 3 && !parse_u64(argv[2], &max_candidates)) {
        print_usage(argv[0]);
        std::fprintf(stderr, "Error: invalid arguments.\n");
        return 2;
    }
    if (argc >= 4 && !parse_u64(argv[3], &parsed_threads)) {
        print_usage(argv[0]);
        std::fprintf(stderr, "Error: invalid arguments.\n");
        return 2;
    }
    if (argc >= 5 && !parse_u64(argv[4], &requested_blocks)) {
        print_usage(argv[0]);
        std::fprintf(stderr, "Error: invalid arguments.\n");
        return 2;
    }

    if (n < 9 || (n % 2) == 0 || n > static_cast<uint64_t>(INT64_MAX) ||
        max_candidates == 0 || parsed_threads == 0 ||
        parsed_threads > UINT_MAX || requested_blocks > UINT_MAX) {
        print_usage(argv[0]);
        std::fprintf(stderr, "Error: invalid arguments.\n");
        return 2;
    }

    cuda_status = cudaGetDeviceCount(&device_count);
    if (cuda_status != cudaSuccess || device_count <= 0) {
        std::fprintf(stderr, "CUDA device unavailable: %s\n",
                     cudaGetErrorString(cuda_status));
        return 3;
    }

    cuda_status = cudaSetDevice(0);
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "Could not select CUDA device 0: %s\n",
                     cudaGetErrorString(cuda_status));
        return 3;
    }

    cuda_status = cudaGetDeviceProperties(&properties, 0);
    if (cuda_status != cudaSuccess) {
        std::fprintf(stderr, "Could not read CUDA device properties: %s\n",
                     cudaGetErrorString(cuda_status));
        return 3;
    }

    return execute_cuda_search(
        n, max_candidates, static_cast<unsigned int>(parsed_threads),
        requested_blocks, properties);
}
