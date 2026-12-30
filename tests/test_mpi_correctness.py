#!/usr/bin/env python3
"""LCS-style correctness campaign for the MPI Fermat implementation.

The MPI executable performs the factorization and prints a Metric | Value
table. Python launches it and independently validates the mathematical result.

Run from the project root:
    python3 tests/test_mpi_correctness.py

Optional environment overrides:
    RSA_MPI_EXE=/absolute/path/to/rsa_mpi
    MPIEXEC=mpirun
    MPI_PROCESS_COUNTS=1,2,4,6,8,10,12,14,16,18,20
    MPI_TEST_TIMEOUT=120
"""

from __future__ import annotations

import csv
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE = Path(os.environ.get("RSA_MPI_EXE", ROOT / "rsa_mpi")).expanduser()
MPIEXEC = os.environ.get("MPIEXEC") or shutil.which("mpirun") or shutil.which("mpiexec")
PROCESS_COUNTS = [int(value) for value in os.environ.get(
    "MPI_PROCESS_COUNTS", "1,2,4,6,8,10,12,14,16,18,20"
).split(",") if value.strip()]
TIMEOUT_SECONDS = int(os.environ.get("MPI_TEST_TIMEOUT", "120"))
BATCH_SIZE = 4096
# Open MPI must be told to count hardware threads as available slots for these runs.
HWTHREAD_PROCESS_COUNTS = {16, 18, 20}

CORRECTNESS_DIR = ROOT / "results" / "correctness"
LOG_DIR = ROOT / "results" / "logs"
CSV_PATH = CORRECTNESS_DIR / "mpi_fermat_correctness.csv"
LOG_PATH = LOG_DIR / "mpi_fermat_correctness.log"

# Deterministic Miller-Rabin bases valid for the complete uint64 range.
_MR_BASES_64 = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


@dataclass(frozen=True)
class FactorCase:
    test_id: str
    p: int
    q: int
    max_candidates: int
    category: str

    @property
    def n(self) -> int:
        return self.p * self.q


# All factors are known primes. The Python oracle verifies the returned result
# without trusting the MPI executable's own status field.
FACTOR_CASES = [
    FactorCase("F01_close_small", 101, 103, 8, "basic"),
    FactorCase("F02_small_nonzero_offset", 101, 157, 16, "candidate_offset"),
    FactorCase("F03_medium_offset", 101, 1_000_003, 600_000, "candidate_offset"),
    FactorCase("F04_30bit_modulus", 1_009, 1_000_003, 600_000, "modulus_size"),
    FactorCase("F05_60bit_close", 1_000_000_007, 1_000_000_009, 16, "modulus_size"),
    FactorCase("F06_60bit_offset", 1_000_000_007, 1_010_000_011, 20_000, "candidate_offset"),
]

# A composite with a deliberately insufficient candidate budget must return
# not_found; a prime modulus must never be reported as non-trivially factored.
NOT_FOUND_CASES = [
    ("N01_prime_modulus", 101, 64),
    ("N02_search_limit", 101 * 157, 2),  # The true offset is 3.
]
INVALID_CASES = [
    ("I01_even_modulus", ["100", "100", "16"]),
    ("I02_too_small", ["7", "100", "16"]),
    ("I03_malformed_modulus", ["10x", "100", "16"]),
    ("I04_zero_candidate_budget", ["10403", "0", "16"]),
]

CSV_FIELDS = [
    "timestamp_utc", "test_id", "category", "modulus", "modulus_bits",
    "expected_p", "expected_q", "processes", "max_candidates",
    "hwthread_cpus", "return_code", "timeout", "status", "actual_p", "actual_q",
    "candidate_offset", "candidates_checked", "mpi_total_elapsed_ms",
    "mpi_sync_elapsed_ms", "driver_elapsed_ms", "stderr_summary",
]


def is_prime_64(number: int) -> bool:
    """Deterministic Miller-Rabin primality test for unsigned 64-bit integers."""
    if number < 2 or number > (1 << 64) - 1:
        return False
    for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if number == prime:
            return True
        if number % prime == 0:
            return False

    odd_part = number - 1
    power_of_two = 0
    while odd_part % 2 == 0:
        odd_part //= 2
        power_of_two += 1

    for base in _MR_BASES_64:
        base %= number
        if base == 0:
            continue
        value = pow(base, odd_part, number)
        if value in (1, number - 1):
            continue
        for _ in range(power_of_two - 1):
            value = (value * value) % number
            if value == number - 1:
                break
        else:
            return False
    return True


def parse_result(stdout: str) -> dict[str, Any]:
    """Parse the rank-zero Metric | Value table printed by the MPI program."""
    fields: dict[str, str] = {}
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        columns = [part.strip() for part in stripped.strip("|").split("|")]
        if len(columns) != 2 or columns[0] == "Metric":
            continue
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
        ("Factor p", "p"), ("Factor q", "q"), ("x", "x"),
        ("y", "y"), ("Candidate offset", "candidate_offset"),
    ):
        value = fields.get(table_name, "-")
        if value != "-":
            result[result_name] = int(value)
    return result


def mpi_environment() -> dict[str, str]:
    environment = os.environ.copy()
    # Open MPI requires explicit opt-in when running as root in a disposable VM.
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        environment.setdefault("OMPI_ALLOW_RUN_AS_ROOT", "1")
        environment.setdefault("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM", "1")
    return environment


def uses_hwthread_cpus(processes: int) -> bool:
    return processes in HWTHREAD_PROCESS_COUNTS


def run_mpi(processes: int, arguments: list[str]) -> dict[str, Any]:
    if MPIEXEC is None:
        raise RuntimeError("MPI launcher not found. Install Open MPI or MPICH.")
    command = [MPIEXEC]
    if uses_hwthread_cpus(processes):
        command.append("--use-hwthread-cpus")
    command.extend(["-np", str(processes), str(EXECUTABLE), *arguments])
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
            env=mpi_environment(),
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
        return {
            "command": command,
            "return_code": None,
            "stdout": error.stdout or "",
            "stderr": error.stderr or "",
            "timeout": True,
            "driver_ms": driver_ms,
        }


def base_record(test_id: str, category: str, **values: Any) -> dict[str, Any]:
    record = {field: "" for field in CSV_FIELDS}
    record.update({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_id": test_id,
        "category": category,
    })
    record.update(values)
    return record


def run_factor_case(case: FactorCase, processes: int) -> tuple[bool, dict[str, Any], str]:
    run = run_mpi(processes, [str(case.n), str(case.max_candidates), str(BATCH_SIZE)])
    record = base_record(
        case.test_id, case.category,
        modulus=case.n,
        modulus_bits=case.n.bit_length(),
        expected_p=case.p,
        expected_q=case.q,
        processes=processes,
        hwthread_cpus=uses_hwthread_cpus(processes),
        max_candidates=case.max_candidates,
        return_code=run["return_code"],
        timeout=run["timeout"],
        driver_elapsed_ms=f'{run["driver_ms"]:.6f}',
    )
    if run["timeout"]:
        record["status"] = "TIMEOUT"
        return False, record, "MPI process exceeded the configured timeout"
    if run["return_code"] != 0:
        record["status"] = "CRASH"
        return False, record, f"Non-zero exit code: {run['return_code']}"

    try:
        result = parse_result(run["stdout"])
        if result.get("status") != "found":
            raise AssertionError(f"Expected status=found, received {result.get('status')!r}")
        p_found, q_found = int(result["p"]), int(result["q"])
        if p_found * q_found != case.n:
            raise AssertionError("Returned factors do not multiply to N")
        if {p_found, q_found} != {case.p, case.q}:
            raise AssertionError("Returned factors differ from the expected factors")
        if not is_prime_64(p_found) or not is_prime_64(q_found):
            raise AssertionError("At least one returned factor is not prime")
        if int(result["n"]) != case.n:
            raise AssertionError("Reported modulus differs from submitted modulus")
        if int(result["processes"]) != processes:
            raise AssertionError("Reported process count differs from requested count")
        if int(result["candidate_offset"]) >= case.max_candidates:
            raise AssertionError("Reported candidate offset exceeds the search budget")
        if int(result["candidates_checked"]) <= 0:
            raise AssertionError("Candidate count must be positive")
        total_elapsed_ms = float(result["total_elapsed_ms"])
        sync_elapsed_ms = float(result["sync_elapsed_ms"])
        if not math.isfinite(total_elapsed_ms) or total_elapsed_ms < 0:
            raise AssertionError("Invalid MPI total elapsed time")
        if not math.isfinite(sync_elapsed_ms) or sync_elapsed_ms < 0:
            raise AssertionError("Invalid MPI synchronization time")
        if sync_elapsed_ms > total_elapsed_ms + 0.001:
            raise AssertionError("MPI synchronization time exceeds total MPI time")

        record.update({
            "status": "PASS",
            "actual_p": p_found,
            "actual_q": q_found,
            "candidate_offset": result["candidate_offset"],
            "candidates_checked": result["candidates_checked"],
            "mpi_total_elapsed_ms": f"{total_elapsed_ms:.6f}",
            "mpi_sync_elapsed_ms": f"{sync_elapsed_ms:.6f}",
        })
        return True, record, ""
    except (KeyError, TypeError, ValueError, AssertionError) as error:
        record["status"] = "PARSE_ERROR" if isinstance(error, (KeyError, TypeError, ValueError)) else "FAIL"
        return False, record, f"{error}; stdout={run['stdout']!r}; stderr={run['stderr']!r}"


def run_not_found_case(test_id: str, n: int, budget: int, processes: int) -> tuple[bool, dict[str, Any], str]:
    run = run_mpi(processes, [str(n), str(budget), "16"])
    record = base_record(
        test_id, "not_found",
        modulus=n, modulus_bits=n.bit_length(), processes=processes,
        hwthread_cpus=uses_hwthread_cpus(processes),
        max_candidates=budget, return_code=run["return_code"],
        timeout=run["timeout"], driver_elapsed_ms=f'{run["driver_ms"]:.6f}',
    )
    if run["timeout"]:
        record["status"] = "TIMEOUT"
        return False, record, "MPI process exceeded the configured timeout"
    if run["return_code"] != 0:
        record["status"] = "CRASH"
        return False, record, f"Non-zero exit code: {run['return_code']}"
    try:
        result = parse_result(run["stdout"])
        if result.get("status") != "not_found" or int(result.get("n", -1)) != n:
            raise AssertionError(f"Unexpected no-factorization result: {result}")
        record.update({
            "status": "PASS",
            "candidates_checked": result.get("candidates_checked", ""),
            "mpi_total_elapsed_ms": f'{float(result["total_elapsed_ms"]):.6f}',
            "mpi_sync_elapsed_ms": f'{float(result["sync_elapsed_ms"]):.6f}',
        })
        return True, record, ""
    except (KeyError, TypeError, ValueError, AssertionError) as error:
        record["status"] = "FAIL"
        return False, record, f"{error}; stdout={run['stdout']!r}"


def run_invalid_case(test_id: str, arguments: list[str], processes: int) -> tuple[bool, dict[str, Any], str]:
    run = run_mpi(processes, arguments)
    record = base_record(
        test_id, "invalid_input", processes=processes,
        hwthread_cpus=uses_hwthread_cpus(processes),
        return_code=run["return_code"], timeout=run["timeout"],
        driver_elapsed_ms=f'{run["driver_ms"]:.6f}',
    )
    if run["timeout"]:
        record["status"] = "TIMEOUT"
        return False, record, "Invalid-input invocation timed out"
    passed = run["return_code"] not in (0, None) and "invalid arguments" in run["stderr"].lower()
    record["status"] = "PASS" if passed else "FAIL"
    return passed, record, "" if passed else (
        f"Expected non-zero exit and invalid-arguments diagnostic; "
        f"exit={run['return_code']}, stderr={run['stderr']!r}"
    )


def main() -> int:
    CORRECTNESS_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if MPIEXEC is None:
        print("ERROR: mpirun/mpiexec not found. Install Open MPI or MPICH.", file=sys.stderr)
        return 2
    if not EXECUTABLE.is_file():
        print(f"ERROR: MPI executable not found: {EXECUTABLE}", file=sys.stderr)
        print("Compile it first; see the MPI section in README.md.", file=sys.stderr)
        return 2
    if not PROCESS_COUNTS or any(count < 1 for count in PROCESS_COUNTS):
        print("ERROR: MPI_PROCESS_COUNTS must contain positive integers.", file=sys.stderr)
        return 2

    records: list[dict[str, Any]] = []
    failures: list[str] = []
    total = 0
    passed = 0
    lines = ["MPI Fermat correctness campaign", "=" * 34]

    for case in FACTOR_CASES:
        for processes in PROCESS_COUNTS:
            total += 1
            success, record, detail = run_factor_case(case, processes)
            records.append(record)
            passed += int(success)
            label = "PASS" if success else str(record["status"])
            hwthreads = "yes" if uses_hwthread_cpus(processes) else "no"
            lines.append(f"{label:11} {case.test_id:28} processes={processes} "
                         f"--use-hwthread-cpus={hwthreads}")
            if not success:
                failures.append(f"{case.test_id} / P={processes}: {detail}")

    # Exercise P > number of candidate offsets: N=101*157 has offset 3.
    for test_id, n, budget in NOT_FOUND_CASES:
        total += 1
        success, record, detail = run_not_found_case(test_id, n, budget, max(PROCESS_COUNTS))
        records.append(record)
        passed += int(success)
        lines.append(f"{'PASS' if success else record['status']:11} {test_id} "
                     f"processes={max(PROCESS_COUNTS)} "
                     f"--use-hwthread-cpus={'yes' if uses_hwthread_cpus(max(PROCESS_COUNTS)) else 'no'}")
        if not success:
            failures.append(f"{test_id}: {detail}")

    for test_id, arguments in INVALID_CASES:
        total += 1
        success, record, detail = run_invalid_case(test_id, arguments, max(PROCESS_COUNTS))
        records.append(record)
        passed += int(success)
        lines.append(f"{'PASS' if success else record['status']:11} {test_id} "
                     f"processes={max(PROCESS_COUNTS)} "
                     f"--use-hwthread-cpus={'yes' if uses_hwthread_cpus(max(PROCESS_COUNTS)) else 'no'}")
        if not success:
            failures.append(f"{test_id}: {detail}")

    failed = total - passed
    lines.extend([
        "",
        "Correctness test summary",
        "------------------------",
        f"Total:   {total}",
        f"Passed:  {passed}",
        f"Failed:  {failed}",
        f"Status:  {'PASS' if failed == 0 else 'FAIL'}",
        f"Process counts: {PROCESS_COUNTS}",
        f"CSV: {CSV_PATH.relative_to(ROOT)}",
    ])
    if failures:
        lines.append("\nFailure details:")
        lines.extend(f"- {failure}" for failure in failures)

    with CSV_PATH.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(records)

    output = "\n".join(lines)
    print(output)
    LOG_PATH.write_text(output + "\n", encoding="utf-8")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
