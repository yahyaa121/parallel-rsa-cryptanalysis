# Parallel RSA Cryptanalysis — Educational Lab

![C](https://img.shields.io/badge/C-00599C?style=flat-square&logo=c&logoColor=white) ![OpenSSL](https://img.shields.io/badge/OpenSSL-721412?style=flat-square&logo=openssl&logoColor=white) ![MPI](https://img.shields.io/badge/MPI-2764A5?style=flat-square) ![CUDA](https://img.shields.io/badge/CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)

This repository contains an educational RSA recovery pipeline built around **OpenSSL BIGNUM**, Fermat factorization, MPI, and CUDA. Python scripts build or launch the native programs, run correctness/integration tests, collect benchmark measurements, and write CSV/log outputs.

> **Important scope note:** OpenSSL performs the RSA big-integer operations (key setup, encryption, private-key reconstruction, and decryption). The current MPI and CUDA Fermat implementations operate on unsigned 64-bit integer moduli (`N <= INT64_MAX`). They are not 1024-bit RSA factorization implementations. The integration test therefore uses a small educational RSA key that fits the factorization implementations' supported range. The standalone OpenSSL BIGNUM test is a separate test of the OpenSSL layer.

## Recorded validation

| Test campaign | Passing cases |
|---|---:|
| MPI factorization | 72 / 72 |
| CUDA factorization and launch configurations | 220 / 220 |

The recorded benchmark dataset covers 33 MPI and 81 CUDA workload/configuration combinations. This work is limited to synthetic educational RSA moduli and does not demonstrate recovery of production-strength RSA keys.

[Benchmark data](results/performance/) · [Correctness results](results/correctness/)

## 1. Repository layout

```text
project-RSA/
├── src/
│   ├── rsa_openssl.c / rsa_openssl.h       # RSA operations using OpenSSL BIGNUM
│   ├── rsa_recovery_cli.c                  # Generate/recover/decrypt integration adapter
│   ├── fermat.h                            # Shared Fermat helpers
│   ├── fermat_mpi.c                        # MPI factorization
│   └── fermat_cuda.cu                      # CUDA factorization
├── tests/
│   ├── test_rsa_openssl.py                # Standalone OpenSSL BIGNUM tests
│   ├── test_mpi_correctness.py            # MPI correctness campaign
│   ├── test_cuda_launch_configurations.py # CUDA correctness/configuration campaign
│   ├── test_integration.py                 # End-to-end RSA + MPI/CUDA recovery
│   ├── benchmark_mpi.py                    # MPI process-count benchmark
│   └── benchmark_cuda_launch_configurations.py # CUDA launch-layout benchmark
├── results/
│   ├── correctness/                        # Correctness CSV files
│   ├── performance/                        # Benchmark CSV files
│   └── RSA_Single_Graphs_Linear/            # Exported performance graphs

```

The `rsa_mpi` and `rsa_cuda` executables, raw logs and academic PDFs remain local and are excluded from version control.

## 2. Requirements

The commands below target Ubuntu Linux.

### Hardware

- An x86-64 Linux computer for the MPI and OpenSSL parts.
- An NVIDIA GPU supported by the installed CUDA Toolkit for CUDA builds and tests.
- A working NVIDIA driver compatible with that CUDA Toolkit.
- Sufficient RAM and disk space for compilation and benchmark output.

CUDA tests and benchmarks cannot run on a machine without a compatible NVIDIA GPU and driver. OpenSSL-only and MPI-only tests can still be run independently.

### Software

| Component | Required tool/package | Purpose |
|---|---|---|
| C compiler | GCC (`gcc`) | Compile the OpenSSL recovery adapter |
| OpenSSL development files | `libssl-dev` (includes `libcrypto`) | OpenSSL BIGNUM API and headers |
| MPI implementation | Open MPI (`openmpi-bin`, `libopenmpi-dev`) or compatible MPICH installation | Compile and run MPI program |
| CUDA | NVIDIA driver and CUDA Toolkit (`nvcc`) | Compile and run CUDA program |
| Python | Python 3.10+ recommended | Run test and benchmark drivers |

The Python scripts use the Python standard library; no third-party Python packages are required by the scripts in this repository.

### Install common Ubuntu packages

```bash
sudo apt update
sudo apt install -y build-essential python3 libssl-dev openmpi-bin libopenmpi-dev
```

Install the NVIDIA driver and CUDA Toolkit using the instructions appropriate for the machine and GPU. Confirm that the tools are available:

```bash
gcc --version
python3 --version
openssl version
mpicc --version
mpirun --version
nvcc --version
nvidia-smi
```

`nvcc` and `nvidia-smi` are required only for the CUDA part. The OpenSSL tests need the OpenSSL development package, not just the `openssl` command-line utility.

## 3. Build the native programs

Run all commands from the repository root (`project-RSA/`).

### 3.1 Build the MPI factorization executable

```bash
mpicc -O3 -std=c11 -Wall -Wextra -Isrc \
    src/fermat_mpi.c -o rsa_mpi
```

### 3.2 Build the CUDA factorization executable

```bash
nvcc -O3 -std=c++14 -Isrc \
    src/fermat_cuda.cu -o rsa_cuda
```

The CUDA compiler architecture is selected by the installed Toolkit's default unless an explicit `-arch=sm_XX` option is added for the target GPU.

### 3.3 Check the generated executables

```bash
ls -lh rsa_mpi rsa_cuda
```

## 4. Run correctness tests

Run these from the project root. Each script reports its result and writes detailed logs/CSV files under `results/`.

### 4.1 Standalone OpenSSL BIGNUM tests

```bash
python3 tests/test_rsa_openssl.py
```

This test compiles `src/rsa_openssl.c` as a temporary shared library linked with `libcrypto`, then exercises the RSA implementation through OpenSSL BIGNUM operations. The temporary library is created outside the repository and removed automatically.

Expected log:

```text
results/logs/rsa_openssl_correctness.log
```

### 4.2 MPI factorization correctness

```bash
python3 tests/test_mpi_correctness.py
```

Requires `rsa_mpi`, `mpirun` (or `mpiexec`), and a working MPI installation.

Expected outputs:

```text
results/correctness/mpi_fermat_correctness.csv
results/logs/mpi_fermat_correctness.log
```

### 4.3 CUDA factorization and launch-configuration correctness

```bash
python3 tests/test_cuda_launch_configurations.py
```

Requires `rsa_cuda`, a compatible NVIDIA GPU, driver, and CUDA runtime.

Expected outputs:

```text
results/correctness/cuda_fermat_launch_correctness.csv
results/logs/cuda_fermat_launch_correctness.log
```

### 4.4 End-to-end RSA recovery integration

Run this after building both native factorization executables and after the relevant correctness tests pass:

```bash
python3 tests/test_integration.py
```

The script compiles `src/rsa_recovery_cli.c` together with `src/rsa_openssl.c` and links against `libcrypto`. It then generates RSA public data, runs MPI and CUDA factorization, reconstructs the private key through OpenSSL, decrypts the ciphertext, and checks that both implementations recover the same factors.

Expected output log:

```text
results/logs/rsa_integration.log
```

## 5. Run the performance benchmarks

Benchmarks are separate from correctness tests. They execute multiple workloads, include warm-up runs, repeat measurements, validate recovered factors, and export raw and summarized CSV data. Run them only after the corresponding correctness campaign succeeds.

### 5.1 MPI process-scaling benchmark

```bash
python3 tests/benchmark_mpi.py
```

Default process counts are `1,2,4,6,8,10,12,14,16,18,20`, with four measured repetitions per configuration. For process counts above the physical-core count, the script requests hardware-thread slots from Open MPI.

Outputs:

```text
results/performance/mpi_fermat_raw.csv
results/performance/mpi_fermat_summary.csv
results/logs/mpi_fermat_benchmark.log
```

### 5.2 CUDA launch-configuration benchmark

```bash
python3 tests/benchmark_cuda_launch_configurations.py
```

The benchmark compares the three launch layouts `<<<1,L>>>`, `<<<L,L>>>`, and `<<<L,1>>>` for `L = 1, 20, 40, ..., 160`. It performs one warm-up and four measured runs per workload/configuration by default.

Outputs:

```text
results/performance/cuda_fermat_launch_raw.csv
results/performance/cuda_fermat_launch_summary.csv
results/logs/cuda_fermat_launch_benchmark.log
```

## 6. Run the programs directly (optional)

The MPI and CUDA executables accept a decimal odd modulus and an optional candidate-search budget. These factorization programs are not general-purpose arbitrary-precision RSA factorization tools.

### MPI

```bash
mpirun -np 4 ./rsa_mpi <odd_N> [max_candidates] [batch_size]
```

Example using a known demonstration modulus:

```bash
mpirun -np 4 ./rsa_mpi 1000000016000000063 32 4096
```

### CUDA

```bash
./rsa_cuda <odd_N> [max_candidates] [threads_per_block] [blocks]
```

Example:

```bash
./rsa_cuda 1000000016000000063 32 256 0
```

A `blocks` value of `0` asks the CUDA program to choose a grid size based on the GPU's multiprocessor count. The exact supported argument ranges are checked by each executable; use `--help` only if implemented by the executable, otherwise run it without arguments to display its usage text.

## 7. Optional test and benchmark settings

The scripts accept environment variables for changing executable paths, timeouts, process counts, and repetitions. Set them before the Python command when needed.

### Integration test

| Variable | Default | Meaning |
|---|---:|---|
| `CC` | detected `cc`/`gcc` | C compiler for recovery adapter |
| `MPIEXEC` | detected `mpirun`/`mpiexec` | MPI launcher |
| `RSA_MPI_PROCESSES` | `4` | MPI processes in integration test |
| `RSA_MPI_EXE` | `./rsa_mpi` | MPI executable path |
| `RSA_CUDA_EXE` | `./rsa_cuda` | CUDA executable path |
| `RSA_INTEGRATION_TIMEOUT` | `180` | Per-command timeout in seconds |
| `RSA_INTEGRATION_CANDIDATE_BUDGET` | `1000000` | Factorization search budget |
| `RSA_CUDA_THREADS` | `256` | CUDA threads per block |
| `RSA_CUDA_BLOCKS` | `0` | CUDA grid blocks; zero selects automatically |

Example:

```bash
RSA_MPI_PROCESSES=4 RSA_CUDA_THREADS=256 python3 tests/test_integration.py
```

### MPI benchmark

| Variable | Default | Meaning |
|---|---:|---|
| `RSA_MPI_EXE` | `./rsa_mpi` | MPI executable path |
| `MPIEXEC` | detected launcher | MPI launcher |
| `MPI_PROCESS_COUNTS` | `1,2,4,6,8,10,12,14,16,18,20` | Process-count sweep |
| `MPI_BENCH_REPETITIONS` | `4` | Measured repetitions |
| `MPI_BENCH_TIMEOUT` | `180` | Timeout per execution in seconds |

Example:

```bash
MPI_PROCESS_COUNTS=1,2,4,8 MPI_BENCH_REPETITIONS=4 python3 tests/benchmark_mpi.py
```

### CUDA benchmark

| Variable | Default | Meaning |
|---|---:|---|
| `RSA_CUDA_EXE` | `./rsa_cuda` | CUDA executable path |
| `CUDA_LAUNCH_BENCH_REPETITIONS` | `4` | Measured repetitions |
| `CUDA_LAUNCH_BENCH_TIMEOUT` | `180` | Timeout per execution in seconds |

Example:

```bash
CUDA_LAUNCH_BENCH_REPETITIONS=4 python3 tests/benchmark_cuda_launch_configurations.py
```

## 8. Recommended run order for evaluation

A professor or reviewer can follow this sequence from the project root:

```bash
# 1. Build native factorization programs
mpicc -O3 -std=c11 -Wall -Wextra -Isrc src/fermat_mpi.c -o rsa_mpi
nvcc -O3 -std=c++14 -Isrc src/fermat_cuda.cu -o rsa_cuda

# 2. Test the OpenSSL BIGNUM layer
python3 tests/test_rsa_openssl.py

# 3. Test the parallel factorization implementations
python3 tests/test_mpi_correctness.py
python3 tests/test_cuda_launch_configurations.py

# 4. Verify the complete RSA recovery pipeline
python3 tests/test_integration.py

# 5. Reproduce performance measurements (optional; takes longer)
python3 tests/benchmark_mpi.py
python3 tests/benchmark_cuda_launch_configurations.py
```

If the evaluation machine has no NVIDIA GPU, skip the CUDA build, CUDA correctness test, CUDA benchmark, and full integration test. Run the OpenSSL and MPI checks separately. The full integration test requires both `rsa_mpi` and `rsa_cuda`.

## 9. Results and logs

- `results/correctness/`: machine-readable correctness results.
- `results/performance/`: raw and aggregated benchmark measurements.
- `results/logs/`: detailed console output captured by test and benchmark scripts.
- `results/RSA_Single_Graphs_Linear/`: graph images used in the report.
- `report/`: final written report.

The scripts overwrite their corresponding output files when the same test or benchmark is run again. Copy important previous results elsewhere before rerunning if you need to preserve them.

## 10. Experimental and security limitations

- The Fermat factorization implementations use fixed-width 64-bit integer arithmetic and enforce their documented input limits. OpenSSL BIGNUM support in the RSA layer does not make the MPI/CUDA factorization code arbitrary precision.
- The end-to-end integration key is deliberately small enough for the current factorization implementations. It is an educational demonstration, not secure RSA key generation.
- Fermat factorization is effective when the two prime factors are sufficiently close; runtime increases as their difference grows.
- Benchmark timings depend on CPU/GPU model, core/thread availability, driver, CUDA Toolkit, MPI implementation, system load, and power/thermal state. Results from different machines are not directly comparable without matching conditions.
- This project is for coursework and algorithm experimentation. Do not use its weak-key generator or recovery pipeline to protect real data.

## 11. Troubleshooting

- **`mpicc: command not found`:** install an MPI development package, such as `libopenmpi-dev`, and its runtime (`openmpi-bin`).
- **`mpirun` refuses to launch:** confirm the MPI runtime is installed and that the requested process count is permitted by the machine. Avoid running MPI as root unless the environment explicitly requires it.
- **`nvcc: command not found`:** install/configure the CUDA Toolkit and ensure its `bin` directory is on `PATH`.
- **CUDA reports no device or driver:** check `nvidia-smi`, the loaded NVIDIA driver, and compatibility with the installed CUDA Toolkit.
- **OpenSSL header not found:** install `libssl-dev` and confirm `openssl/bn.h` is available to the compiler.
- **Integration test cannot find an executable:** build `rsa_mpi` and `rsa_cuda` in the project root, or set `RSA_MPI_EXE` / `RSA_CUDA_EXE` to their absolute paths.
- **MPI benchmark fails only at high process counts:** the default sweep includes counts up to 20 and may require hardware-thread slots. Adjust `MPI_PROCESS_COUNTS` to match the evaluation machine.

## License

The original project code is licensed under the [MIT License](LICENSE). Third-party materials retain their respective licenses and rights.
