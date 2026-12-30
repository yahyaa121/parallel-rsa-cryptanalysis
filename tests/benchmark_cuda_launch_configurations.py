#!/usr/bin/env python3
"""Benchmark CUDA Fermat using the professor's three launch layouts.

Run from the project root after the matching correctness campaign passes:
    python3 tests/benchmark_cuda_launch_configurations.py

For each L in [1, 20, ..., 160], this tests:
    A: <<<1, L>>>
    B: <<<L, L>>>
    C: <<<L, 1>>>

Each workload/configuration receives one warm-up and four measured runs.

Optional environment overrides:
    RSA_CUDA_EXE=/absolute/path/to/rsa_cuda
    CUDA_LAUNCH_BENCH_REPETITIONS=4
    CUDA_LAUNCH_BENCH_TIMEOUT=180
"""

from __future__ import annotations

import csv
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE = Path(os.environ.get("RSA_CUDA_EXE", ROOT / "rsa_cuda")).expanduser()
REPETITIONS = int(os.environ.get("CUDA_LAUNCH_BENCH_REPETITIONS", "4"))
TIMEOUT_SECONDS = int(os.environ.get("CUDA_LAUNCH_BENCH_TIMEOUT", "180"))
LAUNCH_N_VALUES = [1, 20, 40, 60, 80, 100, 120, 140, 160]

RESULT_DIR = ROOT / "results" / "performance"
LOG_DIR = ROOT / "results" / "logs"
RAW_CSV = RESULT_DIR / "cuda_fermat_launch_raw.csv"
SUMMARY_CSV = RESULT_DIR / "cuda_fermat_launch_summary.csv"
LOG_PATH = LOG_DIR / "cuda_fermat_launch_benchmark.log"

# The same three workload moduli and candidate budgets used in MPI benchmarks.
WORKLOADS = [
    {"workload_id": "W01_60bit_offset_0", "p": 1_000_000_007,
     "q": 1_000_000_009, "max_candidates": 32},
    {"workload_id": "W02_60bit_offset_12437", "p": 1_000_000_007,
     "q": 1_010_000_011, "max_candidates": 12_500},
    {"workload_id": "W03_60bit_offset_1191151", "p": 1_000_000_007,
     "q": 1_100_000_009, "max_candidates": 1_200_000},
]
MR_BASES_64 = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)

RAW_FIELDS = [
    "timestamp_utc", "workload_id", "launch_layout", "launch_n",
    "cuda_launch_syntax", "modulus", "modulus_bits",
    "candidate_offset_expected", "candidate_offset_actual", "max_candidates",
    "grid_blocks", "threads_per_block", "total_gpu_threads", "sm_count",
    "device", "repetition", "warmup", "cuda_kernel_time_ms",
    "host_wait_for_kernel_ms", "driver_wall_time_ms", "candidates_checked",
    "verification_status",
]
SUMMARY_FIELDS = [
    "workload_id", "modulus", "modulus_bits", "launch_layout", "launch_n",
    "cuda_launch_syntax", "grid_blocks", "threads_per_block",
    "total_gpu_threads", "device", "sm_count", "measured_repetitions",
    "mean_cuda_kernel_time_ms", "stddev_cuda_kernel_time_ms",
    "median_cuda_kernel_time_ms", "mean_host_wait_for_kernel_ms",
    "stddev_host_wait_for_kernel_ms", "median_host_wait_for_kernel_ms",
    "mean_driver_wall_time_ms", "stddev_driver_wall_time_ms",
    "median_driver_wall_time_ms", "mean_candidates_checked", "status",
]


def configurations() -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for launch_n in LAUNCH_N_VALUES:
        result.extend([
            {"layout": "A_one_block_many_threads", "syntax": f"<<<1,{launch_n}>>>",
             "launch_n": launch_n, "blocks": 1, "threads_per_block": launch_n},
            {"layout": "B_many_blocks_many_threads", "syntax": f"<<<{launch_n},{launch_n}>>>",
             "launch_n": launch_n, "blocks": launch_n, "threads_per_block": launch_n},
            {"layout": "C_many_blocks_one_thread", "syntax": f"<<<{launch_n},1>>>",
             "launch_n": launch_n, "blocks": launch_n, "threads_per_block": 1},
        ])
    return result


def is_prime_64(number: int) -> bool:
    if number < 2 or number > (1 << 64) - 1:
        return False
    for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if number == prime:
            return True
        if number % prime == 0:
            return False
    d, power_of_two = number - 1, 0
    while d % 2 == 0:
        d //= 2
        power_of_two += 1
    for base in MR_BASES_64:
        base %= number
        if base == 0:
            continue
        value = pow(base, d, number)
        if value in (1, number - 1):
            continue
        for _ in range(power_of_two - 1):
            value = value * value % number
            if value == number - 1:
                break
        else:
            return False
    return True


def expected_offset(p: int, q: int) -> int:
    n = p * q
    x0 = math.isqrt(n)
    if x0 * x0 < n:
        x0 += 1
    return (p + q) // 2 - x0


def parse_result(stdout: str) -> dict[str, Any]:
    fields: dict[str, str] = {}
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        columns = [part.strip() for part in stripped.strip("|").split("|")]
        if len(columns) == 2 and columns[0] != "Metric":
            fields[columns[0]] = columns[1]
    required = {
        "Status", "Modulus (N)", "Factor p", "Factor q", "Candidate offset",
        "CUDA Device", "SM Count", "Grid Blocks", "Threads per Block",
        "Total GPU Threads", "Candidates Checked", "CUDA Kernel Time (ms)",
        "Host Wait for Kernel (ms)", "Max Threads per Block",
    }
    missing = required.difference(fields)
    if missing:
        raise ValueError(f"CUDA result table missing fields: {sorted(missing)}")
    return {
        "status": fields["Status"].lower().replace(" ", "_"),
        "n": int(fields["Modulus (N)"]),
        "p": int(fields["Factor p"]),
        "q": int(fields["Factor q"]),
        "candidate_offset": int(fields["Candidate offset"]),
        "device": fields["CUDA Device"],
        "sm_count": int(fields["SM Count"]),
        "blocks": int(fields["Grid Blocks"]),
        "threads_per_block": int(fields["Threads per Block"]),
        "total_gpu_threads": int(fields["Total GPU Threads"]),
        "candidates_checked": int(fields["Candidates Checked"]),
        "kernel_time_ms": float(fields["CUDA Kernel Time (ms)"]),
        "host_wait_ms": float(fields["Host Wait for Kernel (ms)"]),
        "max_threads_per_block": int(fields["Max Threads per Block"]),
    }


def run_cuda(n: int, max_candidates: int, config: dict[str, Any]) -> dict[str, Any]:
    command = [
        str(EXECUTABLE), str(n), str(max_candidates),
        str(config["threads_per_block"]), str(config["blocks"]),
    ]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True,
            timeout=TIMEOUT_SECONDS, check=False,
        )
        driver_ms = (time.perf_counter() - started) * 1000.0
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Timeout for command {command}: {error}") from error
    if completed.returncode != 0:
        raise RuntimeError(
            f"CUDA executable failed (exit={completed.returncode})\n"
            f"Command: {command}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return {"result": parse_result(completed.stdout), "driver_ms": driver_ms,
            "command": command}


def validate_result(
    result: dict[str, Any], workload: dict[str, Any], config: dict[str, Any]
) -> None:
    p_expected, q_expected = workload["p"], workload["q"]
    n = p_expected * q_expected
    offset = expected_offset(p_expected, q_expected)
    if result["status"] != "found":
        raise AssertionError(f"Expected FOUND, received {result['status']}")
    if result["n"] != n or result["p"] * result["q"] != n:
        raise AssertionError("Returned modulus/factor product is incorrect")
    if {result["p"], result["q"]} != {p_expected, q_expected}:
        raise AssertionError("Returned factors differ from expected prime factors")
    if not is_prime_64(result["p"]) or not is_prime_64(result["q"]):
        raise AssertionError("A returned factor is not prime")
    if result["candidate_offset"] != offset:
        raise AssertionError(f"Expected offset {offset}, got {result['candidate_offset']}")
    if not (offset + 1 <= result["candidates_checked"] <= workload["max_candidates"]):
        raise AssertionError("Candidate count is outside the expected search range")
    if result["blocks"] != config["blocks"]:
        raise AssertionError("Reported grid blocks do not match requested layout")
    if result["threads_per_block"] != config["threads_per_block"]:
        raise AssertionError("Reported threads per block do not match requested layout")
    expected_threads = config["blocks"] * config["threads_per_block"]
    if result["total_gpu_threads"] != expected_threads:
        raise AssertionError("Reported total GPU threads are inconsistent")
    if result["threads_per_block"] > result["max_threads_per_block"]:
        raise AssertionError("Threads per block exceed the device limit")
    if result["blocks"] <= 0 or result["sm_count"] <= 0:
        raise AssertionError("Invalid CUDA grid/device metadata")
    for metric in ("kernel_time_ms", "host_wait_ms"):
        value = result[metric]
        if not math.isfinite(value) or value < 0:
            raise AssertionError(f"Invalid timing value: {metric}")


def summarize(values: list[float]) -> tuple[float, float, float]:
    if len(values) < 2:
        raise ValueError("At least two measured repetitions are required")
    return statistics.mean(values), statistics.stdev(values), statistics.median(values)


def main() -> int:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not EXECUTABLE.is_file():
        print(f"ERROR: CUDA executable not found: {EXECUTABLE}", file=sys.stderr)
        return 2
    if REPETITIONS < 2 or TIMEOUT_SECONDS <= 0:
        print("ERROR: repetitions must be >= 2 and timeout must be positive.", file=sys.stderr)
        return 2

    configs = configurations()
    raw_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    summary_rows: list[dict[str, Any]] = []
    log_lines = [
        "CUDA Fermat professor launch-layout benchmark",
        "=" * 45,
        f"Executable: {EXECUTABLE}",
        f"Launch N values: {LAUNCH_N_VALUES}",
        "Layouts: A=<<<1,L>>>, B=<<<L,L>>>, C=<<<L,1>>>",
        f"Workloads: {len(WORKLOADS)}",
        f"Launch configurations: {len(configs)}",
        f"Warm-ups: 1 per workload/configuration",
        f"Measured repetitions: {REPETITIONS}",
        "",
    ]

    try:
        # This is a discovery/warm-up call used to obtain device limits. It is
        # also the first workload/configuration's scheduled warm-up.
        for workload_index, workload in enumerate(WORKLOADS):
            p, q = workload["p"], workload["q"]
            n = p * q
            offset = expected_offset(p, q)
            if not is_prime_64(p) or not is_prime_64(q):
                raise ValueError(f"Non-prime factors in {workload['workload_id']}")
            if workload["max_candidates"] <= offset:
                raise ValueError(f"Candidate budget too small for {workload['workload_id']}")

            for config_index, config in enumerate(configs):
                group_key = (workload["workload_id"], config["layout"], config["launch_n"])
                grouped[group_key] = []

                warmup_run = run_cuda(n, workload["max_candidates"], config)
                warmup_result = warmup_run["result"]
                validate_result(warmup_result, workload, config)
                if config_index == 0 and workload_index == 0:
                    max_tpb = warmup_result["max_threads_per_block"]
                    log_lines.extend([
                        f"CUDA device: {warmup_result['device']}",
                        f"Streaming multiprocessors: {warmup_result['sm_count']}",
                        f"Maximum threads per block: {max_tpb}",
                        "",
                    ])
                if config["threads_per_block"] > warmup_result["max_threads_per_block"]:
                    raise RuntimeError(
                        f"Unsupported launch configuration {config['syntax']}: "
                        f"device maximum is {warmup_result['max_threads_per_block']} threads/block"
                    )
                log_lines.append(
                    f"WARMUP PASS {workload['workload_id']} {config['syntax']} "
                    f"blocks={warmup_result['blocks']} "
                    f"total_threads={warmup_result['total_gpu_threads']}"
                )

                for repetition in range(1, REPETITIONS + 1):
                    run = run_cuda(n, workload["max_candidates"], config)
                    result = run["result"]
                    validate_result(result, workload, config)
                    row = {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "workload_id": workload["workload_id"],
                        "launch_layout": config["layout"],
                        "launch_n": config["launch_n"],
                        "cuda_launch_syntax": config["syntax"],
                        "modulus": n,
                        "modulus_bits": n.bit_length(),
                        "candidate_offset_expected": offset,
                        "candidate_offset_actual": result["candidate_offset"],
                        "max_candidates": workload["max_candidates"],
                        "grid_blocks": result["blocks"],
                        "threads_per_block": result["threads_per_block"],
                        "total_gpu_threads": result["total_gpu_threads"],
                        "sm_count": result["sm_count"],
                        "device": result["device"],
                        "repetition": repetition,
                        "warmup": False,
                        "cuda_kernel_time_ms": f"{result['kernel_time_ms']:.9f}",
                        "host_wait_for_kernel_ms": f"{result['host_wait_ms']:.9f}",
                        "driver_wall_time_ms": f"{run['driver_ms']:.9f}",
                        "candidates_checked": result["candidates_checked"],
                        "verification_status": "PASS",
                    }
                    raw_rows.append(row)
                    grouped[group_key].append(row)
                    log_lines.append(
                        f"PASS {workload['workload_id']} {config['syntax']} "
                        f"rep={repetition} kernel={result['kernel_time_ms']:.6f} ms "
                        f"host_wait={result['host_wait_ms']:.6f} ms "
                        f"driver={run['driver_ms']:.6f} ms "
                        f"checked={result['candidates_checked']}"
                    )

        for (workload_id, layout, launch_n), rows in grouped.items():
            workload = next(item for item in WORKLOADS if item["workload_id"] == workload_id)
            config = next(
                item for item in configs
                if item["layout"] == layout and item["launch_n"] == launch_n
            )
            kernel_values = [float(row["cuda_kernel_time_ms"]) for row in rows]
            host_values = [float(row["host_wait_for_kernel_ms"]) for row in rows]
            driver_values = [float(row["driver_wall_time_ms"]) for row in rows]
            kernel_mean, kernel_std, kernel_median = summarize(kernel_values)
            host_mean, host_std, host_median = summarize(host_values)
            driver_mean, driver_std, driver_median = summarize(driver_values)
            summary_rows.append({
                "workload_id": workload_id,
                "modulus": workload["p"] * workload["q"],
                "modulus_bits": (workload["p"] * workload["q"]).bit_length(),
                "launch_layout": layout,
                "launch_n": launch_n,
                "cuda_launch_syntax": config["syntax"],
                "grid_blocks": config["blocks"],
                "threads_per_block": config["threads_per_block"],
                "total_gpu_threads": config["blocks"] * config["threads_per_block"],
                "device": rows[0]["device"],
                "sm_count": rows[0]["sm_count"],
                "measured_repetitions": len(rows),
                "mean_cuda_kernel_time_ms": f"{kernel_mean:.9f}",
                "stddev_cuda_kernel_time_ms": f"{kernel_std:.9f}",
                "median_cuda_kernel_time_ms": f"{kernel_median:.9f}",
                "mean_host_wait_for_kernel_ms": f"{host_mean:.9f}",
                "stddev_host_wait_for_kernel_ms": f"{host_std:.9f}",
                "median_host_wait_for_kernel_ms": f"{host_median:.9f}",
                "mean_driver_wall_time_ms": f"{driver_mean:.9f}",
                "stddev_driver_wall_time_ms": f"{driver_std:.9f}",
                "median_driver_wall_time_ms": f"{driver_median:.9f}",
                "mean_candidates_checked": f"{statistics.mean([row['candidates_checked'] for row in rows]):.3f}",
                "status": "PASS",
            })

    except (RuntimeError, ValueError, KeyError, TypeError, AssertionError) as error:
        log_lines.extend(["", f"BENCHMARK ABORTED: {error}"])
        LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        print("\n".join(log_lines))
        return 1

    with RAW_CSV.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=RAW_FIELDS)
        writer.writeheader()
        writer.writerows(raw_rows)
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Print a compact terminal table grouped by workload and launch syntax.
    widths = [26, 12, 10, 8, 8, 16, 16, 16]
    headers = ["Workload", "Launch", "Blocks", "TPB", "Threads",
               "Mean Kernel", "Mean Host Wait", "Mean Driver"]
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def render(values: list[str]) -> str:
        return "|" + "|".join(
            f" {value:<{width}} " for value, width in zip(values, widths)
        ) + "|"

    table = ["CUDA launch-layout benchmark summary (times in ms)", border,
             render(headers), border]
    for row in summary_rows:
        table.append(render([
            str(row["workload_id"]), str(row["cuda_launch_syntax"]),
            str(row["grid_blocks"]), str(row["threads_per_block"]),
            str(row["total_gpu_threads"]), str(row["mean_cuda_kernel_time_ms"]),
            str(row["mean_host_wait_for_kernel_ms"]),
            str(row["mean_driver_wall_time_ms"]),
        ]))
    table.append(border)

    warmups = len(grouped)
    log_lines.extend([
        "", *table, "",
        f"Launch configurations: {len(configs)}",
        f"Workloads: {len(WORKLOADS)}",
        f"Warm-up executions: {warmups}",
        f"Measured executions: {len(raw_rows)}",
        f"Total executions: {warmups + len(raw_rows)}",
        f"Raw CSV: {RAW_CSV.relative_to(ROOT)}",
        f"Summary CSV: {SUMMARY_CSV.relative_to(ROOT)}",
        "Status: PASS",
    ])
    output_text = "\n".join(log_lines)
    print(output_text)
    LOG_PATH.write_text(output_text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
