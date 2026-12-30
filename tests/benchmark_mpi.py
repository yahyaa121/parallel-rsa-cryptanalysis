#!/usr/bin/env python3
"""Reproducible MPI Fermat benchmark driver.

The MPI program performs Fermat factorization. Python controls workloads,
process-count sweeps, warm-ups, repetitions, validation, and CSV output.

Run from the project root:
    python3 tests/benchmark_mpi.py

Optional environment overrides:
    RSA_MPI_EXE=/absolute/path/to/rsa_mpi
    MPIEXEC=mpirun
    MPI_PROCESS_COUNTS=1,2,4,6,8,10,12,14,16,18,20
    MPI_BENCH_REPETITIONS=4
    MPI_BENCH_TIMEOUT=180
"""

from __future__ import annotations

import csv
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE = Path(os.environ.get("RSA_MPI_EXE", ROOT / "rsa_mpi")).expanduser()
MPIEXEC = os.environ.get("MPIEXEC") or shutil.which("mpirun") or shutil.which("mpiexec")
PROCESS_COUNTS = [int(value) for value in os.environ.get(
    "MPI_PROCESS_COUNTS", "1,2,4,6,8,10,12,14,16,18,20"
).split(",") if value.strip()]
REPETITIONS = int(os.environ.get("MPI_BENCH_REPETITIONS", "4"))
TIMEOUT_SECONDS = int(os.environ.get("MPI_BENCH_TIMEOUT", "180"))
BATCH_SIZE = 4096
# Open MPI must be told to count hardware threads as available slots for these runs.
HWTHREAD_PROCESS_COUNTS = {16, 18, 20}

RESULT_DIR = ROOT / "results" / "performance"
LOG_DIR = ROOT / "results" / "logs"
RAW_CSV = RESULT_DIR / "mpi_fermat_raw.csv"
SUMMARY_CSV = RESULT_DIR / "mpi_fermat_summary.csv"
LOG_PATH = LOG_DIR / "mpi_fermat_benchmark.log"

# These same N values should be reused by CUDA benchmarks. Their factors are
# benchmark metadata only; the factors are never passed to the MPI executable.
# The workloads cover zero, moderate, and larger Fermat candidate offsets.
WORKLOADS = [
    {"workload_id": "W01_60bit_offset_0", "p": 1_000_000_007,
     "q": 1_000_000_009, "max_candidates": 32},
    {"workload_id": "W02_60bit_offset_12437", "p": 1_000_000_007,
     "q": 1_010_000_011, "max_candidates": 12_500},
    {"workload_id": "W03_60bit_offset_1191151", "p": 1_000_000_007,
     "q": 1_100_000_009, "max_candidates": 1_200_000},
]

RAW_FIELDS = [
    "timestamp_utc", "workload_id", "modulus", "modulus_bits",
    "candidate_offset_expected", "max_candidates", "processes",
    "repetition", "warmup", "hwthread_cpus", "mpi_total_time_ms", "mpi_sync_time_ms",
    "driver_wall_time_ms", "candidates_checked", "verification_status",
]
SUMMARY_FIELDS = [
    "workload_id", "modulus", "modulus_bits", "processes", "hwthread_cpus",
    "measured_repetitions", "mean_mpi_total_time_ms",
    "stddev_mpi_total_time_ms", "median_mpi_total_time_ms",
    "mean_mpi_sync_time_ms", "stddev_mpi_sync_time_ms",
    "median_mpi_sync_time_ms", "mean_driver_wall_time_ms",
    "mean_candidates_checked", "status",
]


def is_prime_64(number: int) -> bool:
    if number < 2:
        return False
    for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if number == prime:
            return True
        if number % prime == 0:
            return False
    d, s = number - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        base %= number
        if base == 0:
            continue
        value = pow(base, d, number)
        if value in (1, number - 1):
            continue
        for _ in range(s - 1):
            value = value * value % number
            if value == number - 1:
                break
        else:
            return False
    return True


def expected_offset(p: int, q: int) -> int:
    n = p * q
    root = math.isqrt(n)
    if root * root < n:
        root += 1
    return (p + q) // 2 - root


def parse_result(stdout: str) -> dict[str, Any]:
    """Parse the MPI program's human-readable Metric | Value table."""
    fields: dict[str, str] = {}
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        columns = [part.strip() for part in stripped.strip("|").split("|")]
        if len(columns) == 2 and columns[0] != "Metric":
            fields[columns[0]] = columns[1]

    required = {
        "Status", "Modulus (N)", "MPI Processes",
        "Candidates Checked", "MPI Total Time (ms)",
        "MPI Synchronization Time (ms)",
    }
    missing = required.difference(fields)
    if missing:
        raise ValueError(f"MPI result table is missing fields: {sorted(missing)}")

    result: dict[str, Any] = {
        "status": fields["Status"].lower().replace(" ", "_"),
        "n": int(fields["Modulus (N)"]),
        "processes": int(fields["MPI Processes"]),
        "candidates_checked": int(fields["Candidates Checked"]),
        "total_elapsed_ms": float(fields["MPI Total Time (ms)"]),
        "sync_elapsed_ms": float(fields["MPI Synchronization Time (ms)"]),
    }
    for table_name, result_name in (
        ("Factor p", "p"), ("Factor q", "q"), ("Candidate offset", "candidate_offset"),
    ):
        value = fields.get(table_name, "-")
        if value != "-":
            result[result_name] = int(value)
    return result


def uses_hwthread_cpus(processes: int) -> bool:
    return processes in HWTHREAD_PROCESS_COUNTS


def run_mpi(n: int, max_candidates: int, processes: int) -> dict[str, Any]:
    command = [MPIEXEC]
    if uses_hwthread_cpus(processes):
        command.append("--use-hwthread-cpus")
    command.extend(["-np", str(processes), str(EXECUTABLE),
                    str(n), str(max_candidates), str(BATCH_SIZE)])
    environment = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        environment.setdefault("OMPI_ALLOW_RUN_AS_ROOT", "1")
        environment.setdefault("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM", "1")

    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
        env=environment,
    )
    driver_ms = (time.perf_counter() - started) * 1000.0
    if completed.returncode != 0:
        raise RuntimeError(
            f"MPI failed (exit={completed.returncode})\n"
            f"Command: {command}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )

    result = parse_result(completed.stdout)
    if result.get("status") != "found":
        raise AssertionError(f"Expected factors, received: {result}")
    return {"result": result, "driver_ms": driver_ms}


def validate_result(result: dict[str, Any], workload: dict[str, Any], processes: int) -> None:
    p_expected, q_expected = workload["p"], workload["q"]
    n = p_expected * q_expected
    p_found, q_found = int(result["p"]), int(result["q"])
    if p_found * q_found != n or {p_found, q_found} != {p_expected, q_expected}:
        raise AssertionError(f"Incorrect factorization: {result}")
    if not is_prime_64(p_found) or not is_prime_64(q_found):
        raise AssertionError("Returned factor is not prime")
    if int(result["processes"]) != processes or int(result["n"]) != n:
        raise AssertionError("MPI output metadata mismatch")
    total_elapsed_ms = float(result["total_elapsed_ms"])
    sync_elapsed_ms = float(result["sync_elapsed_ms"])
    if not math.isfinite(total_elapsed_ms) or total_elapsed_ms < 0:
        raise AssertionError("Invalid MPI total elapsed time")
    if not math.isfinite(sync_elapsed_ms) or sync_elapsed_ms < 0:
        raise AssertionError("Invalid MPI synchronization time")
    if sync_elapsed_ms > total_elapsed_ms + 0.001:
        raise AssertionError("MPI synchronization time exceeds total MPI time")


def main() -> int:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if MPIEXEC is None:
        print("ERROR: mpirun/mpiexec not found.", file=sys.stderr)
        return 2
    if not EXECUTABLE.is_file():
        print(f"ERROR: executable not found: {EXECUTABLE}", file=sys.stderr)
        return 2
    if not PROCESS_COUNTS or any(value < 1 for value in PROCESS_COUNTS):
        print("ERROR: process counts must be positive.", file=sys.stderr)
        return 2
    if REPETITIONS < 2:
        print("ERROR: use at least two measured repetitions.", file=sys.stderr)
        return 2

    raw_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    log_lines = ["MPI Fermat performance benchmark", "=" * 34,
                 f"Warm-ups: 1 per workload/configuration",
                 f"Measured repetitions: {REPETITIONS}",
                 f"Process counts: {PROCESS_COUNTS}", ""]

    try:
        for workload in WORKLOADS:
            p, q = workload["p"], workload["q"]
            n = p * q
            offset = expected_offset(p, q)
            if not is_prime_64(p) or not is_prime_64(q):
                raise ValueError(f"Non-prime benchmark factors in {workload['workload_id']}")
            if workload["max_candidates"] <= offset:
                raise ValueError(f"Candidate budget too small for {workload['workload_id']}")

            for processes in PROCESS_COUNTS:
                group_key = (workload["workload_id"], processes)
                grouped[group_key] = []
                # Warm-up is validated but intentionally excluded from raw measured CSV.
                warmup_run = run_mpi(n, workload["max_candidates"], processes)
                validate_result(warmup_run["result"], workload, processes)
                log_lines.append(
                    f"WARMUP PASS {workload['workload_id']} processes={processes} "
                    f"--use-hwthread-cpus={'yes' if uses_hwthread_cpus(processes) else 'no'}"
                )

                for repetition in range(1, REPETITIONS + 1):
                    run = run_mpi(n, workload["max_candidates"], processes)
                    result = run["result"]
                    validate_result(result, workload, processes)
                    total_ms = float(result["total_elapsed_ms"])
                    sync_ms = float(result["sync_elapsed_ms"])
                    row = {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "workload_id": workload["workload_id"],
                        "modulus": n,
                        "modulus_bits": n.bit_length(),
                        "candidate_offset_expected": offset,
                        "max_candidates": workload["max_candidates"],
                        "processes": processes,
                        "repetition": repetition,
                        "warmup": False,
                        "hwthread_cpus": uses_hwthread_cpus(processes),
                        "mpi_total_time_ms": f"{total_ms:.9f}",
                        "mpi_sync_time_ms": f"{sync_ms:.9f}",
                        "driver_wall_time_ms": f"{run['driver_ms']:.9f}",
                        "candidates_checked": result["candidates_checked"],
                        "verification_status": "PASS",
                    }
                    raw_rows.append(row)
                    grouped[group_key].append(row)
                    log_lines.append(
                        f"PASS {workload['workload_id']} P={processes} "
                        f"rep={repetition} hwthreads={uses_hwthread_cpus(processes)} "
                        f"total={total_ms:.6f} ms "
                        f"sync={sync_ms:.6f} ms "
                        f"driver={run['driver_ms']:.6f} ms"
                    )

    except (subprocess.TimeoutExpired, RuntimeError, ValueError,
            KeyError, TypeError, AssertionError) as error:
        log_lines.extend(["", f"BENCHMARK ABORTED: {error}"])
        LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        print("\n".join(log_lines))
        return 1

    summary_rows = []
    for (workload_id, processes), rows in grouped.items():
        total_values = [float(row["mpi_total_time_ms"]) for row in rows]
        sync_values = [float(row["mpi_sync_time_ms"]) for row in rows]
        driver_values = [float(row["driver_wall_time_ms"]) for row in rows]
        candidate_values = [int(row["candidates_checked"]) for row in rows]
        def statistics(values: list[float]) -> tuple[float, float, float]:
            mean_value = sum(values) / len(values)
            variance_value = sum(
                (value - mean_value) ** 2 for value in values
            ) / (len(values) - 1)
            ordered = sorted(values)
            middle_index = len(ordered) // 2
            median_value = (
                ordered[middle_index]
                if len(ordered) % 2
                else (ordered[middle_index - 1] + ordered[middle_index]) / 2.0
            )
            return mean_value, math.sqrt(variance_value), median_value

        mean_total, std_total, median_total = statistics(total_values)
        mean_sync, std_sync, median_sync = statistics(sync_values)
        summary_rows.append({
            "workload_id": workload_id,
            "modulus": rows[0]["modulus"],
            "modulus_bits": rows[0]["modulus_bits"],
            "processes": processes,
            "hwthread_cpus": uses_hwthread_cpus(processes),
            "measured_repetitions": len(rows),
            "mean_mpi_total_time_ms": f"{mean_total:.9f}",
            "stddev_mpi_total_time_ms": f"{std_total:.9f}",
            "median_mpi_total_time_ms": f"{median_total:.9f}",
            "mean_mpi_sync_time_ms": f"{mean_sync:.9f}",
            "stddev_mpi_sync_time_ms": f"{std_sync:.9f}",
            "median_mpi_sync_time_ms": f"{median_sync:.9f}",
            "mean_driver_wall_time_ms": f"{sum(driver_values)/len(driver_values):.9f}",
            "mean_candidates_checked": f"{sum(candidate_values)/len(candidate_values):.2f}",
            "status": "PASS",
        })

    with RAW_CSV.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=RAW_FIELDS)
        writer.writeheader()
        writer.writerows(raw_rows)
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Print an aligned timing table in addition to the detailed CSV files.
    headers = [
        "Workload", "Bits", "MPI P", "Mean Total (ms)",
        "HW Threads", "Mean Sync (ms)", "Mean Driver (ms)",
    ]
    widths = [30, 6, 6, 16, 10, 16, 18]
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def render_table_row(values: list[str]) -> str:
        return "|" + "|".join(
            f" {value:<{width}} " for value, width in zip(values, widths)
        ) + "|"

    table_lines = [
        "Benchmark timing summary",
        border,
        render_table_row(headers),
        border,
    ]
    for row in summary_rows:
        table_lines.append(render_table_row([
            str(row["workload_id"]),
            str(row["modulus_bits"]),
            str(row["processes"]),
            str(row["mean_mpi_total_time_ms"]),
            "yes" if row["hwthread_cpus"] else "no",
            str(row["mean_mpi_sync_time_ms"]),
            str(row["mean_driver_wall_time_ms"]),
        ]))
    table_lines.append(border)

    log_lines.extend([
        "", *table_lines, "",
        f"Measured rows: {len(raw_rows)}",
        f"Configurations: {len(summary_rows)}",
        f"Raw CSV: {RAW_CSV.relative_to(ROOT)}",
        f"Summary CSV: {SUMMARY_CSV.relative_to(ROOT)}",
        "Status: PASS",
    ])
    output = "\n".join(log_lines)
    print(output)
    LOG_PATH.write_text(output + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
