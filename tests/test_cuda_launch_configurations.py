#!/usr/bin/env python3
"""Correctness campaign for the three professor-requested CUDA launch layouts.

Run from the project root:
    python3 tests/test_cuda_launch_configurations.py

For each L in [1, 20, ..., 160], the campaign tests:
    A: <<<1, L>>>
    B: <<<L, L>>>
    C: <<<L, 1>>>

Six factorization cases and two not-found cases are tested with every layout.
Four invalid-input cases are tested once because they are rejected by the
host-side argument validation before the CUDA kernel is launched.

Optional environment overrides:
    RSA_CUDA_EXE=/absolute/path/to/rsa_cuda
    CUDA_TEST_TIMEOUT=180
"""

from __future__ import annotations

import csv
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE = Path(os.environ.get("RSA_CUDA_EXE", ROOT / "rsa_cuda")).expanduser()
TIMEOUT_SECONDS = int(os.environ.get("CUDA_TEST_TIMEOUT", "180"))

# The professor's N is a launch parameter, not the RSA modulus.
LAUNCH_N_VALUES = [1, 20, 40, 60, 80, 100, 120, 140, 160]

CORRECTNESS_DIR = ROOT / "results" / "correctness"
LOG_DIR = ROOT / "results" / "logs"
CSV_PATH = CORRECTNESS_DIR / "cuda_fermat_launch_correctness.csv"
LOG_PATH = LOG_DIR / "cuda_fermat_launch_correctness.log"

MR_BASES_64 = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)

FACTOR_CASES = [
    ("F01_close_small", 101, 103, 8),
    ("F02_small_nonzero_offset", 101, 157, 16),
    ("F03_medium_offset", 101, 1_000_003, 600_000),
    ("F04_30bit_modulus", 1_009, 1_000_003, 600_000),
    ("F05_60bit_close", 1_000_000_007, 1_000_000_009, 16),
    ("F06_60bit_offset", 1_000_000_007, 1_010_000_011, 20_000),
]
NOT_FOUND_CASES = [
    ("N01_prime_modulus", 101, 64),
    ("N02_search_limit", 101 * 157, 2),
]

CSV_FIELDS = [
    "timestamp_utc", "test_id", "category", "launch_layout", "launch_n",
    "modulus", "modulus_bits", "expected_p", "expected_q",
    "expected_candidate_offset", "max_candidates", "requested_blocks",
    "requested_threads_per_block", "actual_blocks", "actual_threads_per_block",
    "total_gpu_threads", "device", "return_code", "timeout", "status",
    "actual_p", "actual_q", "actual_candidate_offset", "candidates_checked",
    "cuda_kernel_time_ms", "host_wait_for_kernel_ms", "driver_wall_time_ms",
    "stderr_summary",
]


def launch_configurations() -> list[dict[str, Any]]:
    """Build the requested grid/block shapes, including the L=1 baseline."""
    configurations: list[dict[str, Any]] = []
    for launch_n in LAUNCH_N_VALUES:
        configurations.extend([
            {
                "layout": "A_one_block_many_threads",
                "label": f"<<<1,{launch_n}>>>",
                "launch_n": launch_n,
                "blocks": 1,
                "threads_per_block": launch_n,
            },
            {
                "layout": "B_many_blocks_many_threads",
                "label": f"<<<{launch_n},{launch_n}>>>",
                "launch_n": launch_n,
                "blocks": launch_n,
                "threads_per_block": launch_n,
            },
            {
                "layout": "C_many_blocks_one_thread",
                "label": f"<<<{launch_n},1>>>",
                "launch_n": launch_n,
                "blocks": launch_n,
                "threads_per_block": 1,
            },
        ])
    return configurations


def is_prime_64(number: int) -> bool:
    """Deterministic Miller-Rabin primality test for unsigned 64-bit integers."""
    if number < 2 or number > (1 << 64) - 1:
        return False
    for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if number == prime:
            return True
        if number % prime == 0:
            return False

    d = number - 1
    power_of_two = 0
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
    """Parse the executable's human-readable Metric | Value table."""
    fields: dict[str, str] = {}
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        columns = [part.strip() for part in stripped.strip("|").split("|")]
        if len(columns) == 2 and columns[0] != "Metric":
            fields[columns[0]] = columns[1]

    required = {
        "Status", "Modulus (N)", "Grid Blocks", "Threads per Block",
        "Total GPU Threads", "Candidates Checked", "CUDA Kernel Time (ms)",
        "Host Wait for Kernel (ms)", "CUDA Device", "SM Count",
        "Max Threads per Block",
    }
    missing = required.difference(fields)
    if missing:
        raise ValueError(f"CUDA result table is missing fields: {sorted(missing)}")

    result: dict[str, Any] = {
        "status": fields["Status"].lower().replace(" ", "_"),
        "n": int(fields["Modulus (N)"]),
        "blocks": int(fields["Grid Blocks"]),
        "threads_per_block": int(fields["Threads per Block"]),
        "total_gpu_threads": int(fields["Total GPU Threads"]),
        "candidates_checked": int(fields["Candidates Checked"]),
        "kernel_time_ms": float(fields["CUDA Kernel Time (ms)"]),
        "host_wait_ms": float(fields["Host Wait for Kernel (ms)"]),
        "device": fields["CUDA Device"],
        "sm_count": int(fields["SM Count"]),
        "max_threads_per_block": int(fields["Max Threads per Block"]),
    }
    for table_name, result_name in (
        ("Factor p", "p"), ("Factor q", "q"),
        ("Candidate offset", "candidate_offset"),
    ):
        value = fields.get(table_name, "-")
        if value != "-":
            result[result_name] = int(value)
    return result


def run_cuda(
    n: int,
    max_candidates: int,
    configuration: dict[str, Any],
) -> dict[str, Any]:
    command = [
        str(EXECUTABLE), str(n), str(max_candidates),
        str(configuration["threads_per_block"]), str(configuration["blocks"]),
    ]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
        driver_ms = (time.perf_counter() - started) * 1000.0
        return {
            "command": command,
            "return_code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "timeout": False,
            "driver_ms": driver_ms,
        }
    except subprocess.TimeoutExpired as error:
        driver_ms = (time.perf_counter() - started) * 1000.0
        stdout = error.stdout or ""
        stderr = error.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return {
            "command": command,
            "return_code": None,
            "stdout": stdout,
            "stderr": stderr,
            "timeout": True,
            "driver_ms": driver_ms,
        }


def new_record(test_id: str, category: str, configuration: dict[str, Any]) -> dict[str, Any]:
    record = {field: "" for field in CSV_FIELDS}
    record.update({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_id": test_id,
        "category": category,
        "launch_layout": configuration["label"],
        "launch_n": configuration["launch_n"],
        "requested_blocks": configuration["blocks"],
        "requested_threads_per_block": configuration["threads_per_block"],
    })
    return record


def validate_common(
    result: dict[str, Any],
    configuration: dict[str, Any],
    n: int,
    max_candidates: int,
) -> None:
    if result["n"] != n:
        raise AssertionError("Reported modulus does not match input")
    if result["blocks"] != configuration["blocks"]:
        raise AssertionError("Reported grid blocks do not match requested configuration")
    if result["threads_per_block"] != configuration["threads_per_block"]:
        raise AssertionError("Reported threads per block do not match requested configuration")
    expected_threads = configuration["blocks"] * configuration["threads_per_block"]
    if result["total_gpu_threads"] != expected_threads:
        raise AssertionError("Reported total GPU threads are inconsistent")
    if result["threads_per_block"] > result["max_threads_per_block"]:
        raise AssertionError("Launch exceeds the device thread-block limit")
    if result["blocks"] <= 0 or result["sm_count"] <= 0:
        raise AssertionError("Invalid CUDA device or grid metadata")
    if not (0 <= result["candidates_checked"] <= max_candidates):
        raise AssertionError("Candidate count is outside the configured search budget")
    for metric in ("kernel_time_ms", "host_wait_ms"):
        value = float(result[metric])
        if not math.isfinite(value) or value < 0:
            raise AssertionError(f"Invalid timing measurement: {metric}")


def finish_record(
    record: dict[str, Any], run: dict[str, Any], result: dict[str, Any] | None
) -> None:
    record["return_code"] = run["return_code"]
    record["timeout"] = run["timeout"]
    record["driver_wall_time_ms"] = f'{run["driver_ms"]:.9f}'
    record["stderr_summary"] = run["stderr"].strip().replace("\n", " | ")[:500]
    if result is not None:
        record.update({
            "actual_blocks": result.get("blocks", ""),
            "actual_threads_per_block": result.get("threads_per_block", ""),
            "total_gpu_threads": result.get("total_gpu_threads", ""),
            "device": result.get("device", ""),
            "candidates_checked": result.get("candidates_checked", ""),
            "cuda_kernel_time_ms": f'{result["kernel_time_ms"]:.9f}',
            "host_wait_for_kernel_ms": f'{result["host_wait_ms"]:.9f}',
        })


def run_factor_case(
    case: tuple[str, int, int, int], configuration: dict[str, Any]
) -> tuple[bool, dict[str, Any], str]:
    test_id, expected_p, expected_q, max_candidates = case
    n = expected_p * expected_q
    offset_expected = expected_offset(expected_p, expected_q)
    run = run_cuda(n, max_candidates, configuration)
    record = new_record(f"{test_id}_{configuration['layout']}_L{configuration['launch_n']}",
                        "factorization", configuration)
    record.update({
        "modulus": n,
        "modulus_bits": n.bit_length(),
        "expected_p": expected_p,
        "expected_q": expected_q,
        "expected_candidate_offset": offset_expected,
        "max_candidates": max_candidates,
    })

    if run["timeout"]:
        record["status"] = "TIMEOUT"
        finish_record(record, run, None)
        return False, record, "CUDA executable exceeded the configured timeout"
    if run["return_code"] != 0:
        record["status"] = "CRASH"
        finish_record(record, run, None)
        return False, record, f"Non-zero exit code: {run['return_code']}"

    try:
        result = parse_result(run["stdout"])
        validate_common(result, configuration, n, max_candidates)
        if result["status"] != "found":
            raise AssertionError(f"Expected FOUND, received {result['status']}")
        actual_p = int(result["p"])
        actual_q = int(result["q"])
        if actual_p * actual_q != n:
            raise AssertionError("Returned factors do not multiply to N")
        if {actual_p, actual_q} != {expected_p, expected_q}:
            raise AssertionError("Returned factors differ from expected factors")
        if not is_prime_64(actual_p) or not is_prime_64(actual_q):
            raise AssertionError("A returned factor is not prime")
        if result.get("candidate_offset") != offset_expected:
            raise AssertionError(
                f"Expected offset {offset_expected}, got {result.get('candidate_offset')}"
            )
        if result["candidates_checked"] < offset_expected + 1:
            raise AssertionError("Candidate count is smaller than the winning offset plus one")

        record.update({
            "status": "PASS",
            "actual_p": actual_p,
            "actual_q": actual_q,
            "actual_candidate_offset": result["candidate_offset"],
        })
        finish_record(record, run, result)
        return True, record, "PASS"
    except (ValueError, KeyError, AssertionError) as error:
        record["status"] = "FAIL"
        finish_record(record, run, None)
        return False, record, str(error)


def run_not_found_case(
    case: tuple[str, int, int], configuration: dict[str, Any]
) -> tuple[bool, dict[str, Any], str]:
    test_id, n, max_candidates = case
    run = run_cuda(n, max_candidates, configuration)
    record = new_record(f"{test_id}_{configuration['layout']}_L{configuration['launch_n']}",
                        "not_found", configuration)
    record.update({"modulus": n, "modulus_bits": n.bit_length(),
                   "max_candidates": max_candidates})

    if run["timeout"]:
        record["status"] = "TIMEOUT"
        finish_record(record, run, None)
        return False, record, "CUDA executable exceeded the configured timeout"
    if run["return_code"] != 0:
        record["status"] = "CRASH"
        finish_record(record, run, None)
        return False, record, f"Non-zero exit code: {run['return_code']}"

    try:
        result = parse_result(run["stdout"])
        validate_common(result, configuration, n, max_candidates)
        if result["status"] != "not_found":
            raise AssertionError(f"Expected NOT FOUND, received {result['status']}")
        if result["candidates_checked"] != max_candidates:
            raise AssertionError(
                "A not-found search should inspect the complete candidate budget"
            )
        record["status"] = "PASS"
        finish_record(record, run, result)
        return True, record, "PASS"
    except (ValueError, KeyError, AssertionError) as error:
        record["status"] = "FAIL"
        finish_record(record, run, None)
        return False, record, str(error)


def run_invalid_case(
    test_id: str, arguments: list[str], configuration: dict[str, Any]
) -> tuple[bool, dict[str, Any], str]:
    command = [str(EXECUTABLE), *arguments]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True,
            timeout=TIMEOUT_SECONDS, check=False,
        )
        driver_ms = (time.perf_counter() - started) * 1000.0
        run = {
            "return_code": completed.returncode, "stdout": completed.stdout,
            "stderr": completed.stderr, "timeout": False, "driver_ms": driver_ms,
        }
    except subprocess.TimeoutExpired as error:
        driver_ms = (time.perf_counter() - started) * 1000.0
        stdout = error.stdout or ""
        stderr = error.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        run = {
            "return_code": None, "stdout": stdout,
            "stderr": stderr, "timeout": True, "driver_ms": driver_ms,
        }

    record = new_record(test_id, "invalid_input", configuration)
    record["modulus"] = arguments[0]
    expected_code = 2
    passed = not run["timeout"] and run["return_code"] == expected_code
    record["status"] = "PASS" if passed else "FAIL"
    finish_record(record, run, None)
    detail = "PASS" if passed else f"Expected exit code {expected_code}, got {run['return_code']}"
    return passed, record, detail


def main() -> int:
    CORRECTNESS_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if not EXECUTABLE.is_file():
        print(f"ERROR: CUDA executable not found: {EXECUTABLE}", file=sys.stderr)
        return 2
    if TIMEOUT_SECONDS <= 0:
        print("ERROR: CUDA_TEST_TIMEOUT must be positive.", file=sys.stderr)
        return 2

    configurations = launch_configurations()
    records: list[dict[str, Any]] = []
    log_lines = [
        "CUDA Fermat launch-configuration correctness campaign",
        "=" * 52,
        f"Executable: {EXECUTABLE}",
        f"Launch N values: {LAUNCH_N_VALUES}",
        "Layouts: A=<<<1,L>>>, B=<<<L,L>>>, C=<<<L,1>>>",
        f"Launch configurations: {len(configurations)}",
        "Valid-input cases per configuration: 8 (6 factorization + 2 not-found)",
        "Invalid-input cases: 4 (run once; host-side rejection)",
        "",
    ]
    passed_count = 0
    failed_count = 0

    for configuration in configurations:
        log_lines.append(
            f"\nCONFIG {configuration['label']} "
            f"blocks={configuration['blocks']} "
            f"threads_per_block={configuration['threads_per_block']}"
        )
        for case in FACTOR_CASES:
            passed, record, detail = run_factor_case(case, configuration)
            records.append(record)
            passed_count += int(passed)
            failed_count += int(not passed)
            log_lines.append(f"{'PASS' if passed else 'FAIL'} {record['test_id']}: {detail}")
        for case in NOT_FOUND_CASES:
            passed, record, detail = run_not_found_case(case, configuration)
            records.append(record)
            passed_count += int(passed)
            failed_count += int(not passed)
            log_lines.append(f"{'PASS' if passed else 'FAIL'} {record['test_id']}: {detail}")

    # Invalid parameters are rejected before CUDA initialization, so one launch
    # shape is sufficient; repeating them 27 times would not test kernel layout.
    invalid_configuration = configurations[1]  # B: <<<1,1>>> baseline
    invalid_arguments = [
        ("I01_even_modulus", ["100", "100", "1", "1"]),
        ("I02_too_small", ["7", "100", "1", "1"]),
        ("I03_malformed_modulus", ["10x", "100", "1", "1"]),
        ("I04_zero_candidate_budget", ["10403", "0", "1", "1"]),
    ]
    for test_id, arguments in invalid_arguments:
        passed, record, detail = run_invalid_case(
            test_id, arguments, invalid_configuration
        )
        records.append(record)
        passed_count += int(passed)
        failed_count += int(not passed)
        log_lines.append(f"{'PASS' if passed else 'FAIL'} {test_id}: {detail}")

    with CSV_PATH.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(records)

    log_lines.extend([
        "",
        f"Passed: {passed_count}",
        f"Failed: {failed_count}",
        f"Total: {len(records)}",
        f"CSV: {CSV_PATH.relative_to(ROOT)}",
        f"Status: {'PASS' if failed_count == 0 else 'FAIL'}",
    ])
    output_text = "\n".join(log_lines)
    print(output_text)
    LOG_PATH.write_text(output_text + "\n", encoding="utf-8")
    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
