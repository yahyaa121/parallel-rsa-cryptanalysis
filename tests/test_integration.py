#!/usr/bin/env python3
"""End-to-end RSA recovery test through MPI and CUDA Fermat factorization.

Run from the project root:
    python3 tests/test_integration.py

The test builds only the small OpenSSL adapter in a temporary directory.
It does not rebuild, modify, or execute any compilation step for the MPI/CUDA
binaries; those executables are launched locally by this script.

Optional environment overrides:
    CC=gcc
    MPIEXEC=mpirun
    RSA_MPI_PROCESSES=4
    RSA_MPI_EXE=/absolute/path/to/rsa_mpi
    RSA_CUDA_EXE=/absolute/path/to/rsa_cuda
    RSA_INTEGRATION_TIMEOUT=180
    RSA_INTEGRATION_CANDIDATE_BUDGET=1000000
    RSA_CUDA_THREADS=256
    RSA_CUDA_BLOCKS=0
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "src"
MPI_EXE = Path(os.environ.get("RSA_MPI_EXE", ROOT / "rsa_mpi")).expanduser()
CUDA_EXE = Path(os.environ.get("RSA_CUDA_EXE", ROOT / "rsa_cuda")).expanduser()
MPIEXEC = os.environ.get("MPIEXEC") or shutil.which("mpirun") or shutil.which("mpiexec")
CC = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
TIMEOUT_SECONDS = int(os.environ.get("RSA_INTEGRATION_TIMEOUT", "180"))
MPI_PROCESSES = int(os.environ.get("RSA_MPI_PROCESSES", "4"))
MAX_CANDIDATES = int(os.environ.get("RSA_INTEGRATION_CANDIDATE_BUDGET", "1000000"))
MPI_BATCH_SIZE = 4096
CUDA_THREADS = int(os.environ.get("RSA_CUDA_THREADS", "256"))
CUDA_BLOCKS = int(os.environ.get("RSA_CUDA_BLOCKS", "0"))
LOG_PATH = ROOT / "results" / "logs" / "rsa_integration.log"


class IntegrationError(RuntimeError):
    pass


def run_command(
    command: list[str],
    *,
    cwd: Path = ROOT,
    timeout: int = TIMEOUT_SECONDS,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
            shell=False,
        )
    except subprocess.TimeoutExpired as error:
        partial_stdout = error.stdout or ""
        partial_stderr = error.stderr or ""
        raise IntegrationError(
            f"Command timed out after {timeout}s: {command!r}\n"
            f"stdout:\n{partial_stdout}\nstderr:\n{partial_stderr}"
        ) from error
    return completed


def parse_key_value_output(output: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in output.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key:
            values[key] = value
    return values


def parse_factor_table(output: str) -> dict[str, str]:
    """Parse the Metric | Value table emitted by either factorizer."""
    fields: dict[str, str] = {}
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        columns = [part.strip() for part in stripped.strip("|").split("|")]
        if len(columns) == 2 and columns[0] != "Metric":
            fields[columns[0]] = columns[1]

    required = {"Status", "Modulus (N)", "Factor p", "Factor q"}
    missing = required.difference(fields)
    if missing:
        raise IntegrationError(
            f"Factorizer output is missing table fields {sorted(missing)}.\n{output}"
        )
    return fields


def require_success(
    completed: subprocess.CompletedProcess[str], description: str
) -> None:
    if completed.returncode != 0:
        raise IntegrationError(
            f"{description} failed with exit code {completed.returncode}.\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )


def mpi_environment() -> dict[str, str]:
    environment = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        environment.setdefault("OMPI_ALLOW_RUN_AS_ROOT", "1")
        environment.setdefault("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM", "1")
    return environment


def compile_recovery_cli(output_path: Path) -> None:
    if CC is None:
        raise IntegrationError("No C compiler found. Install gcc or set CC.")

    command = [
        CC,
        "-O2",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        f"-I{SOURCE_DIR}",
        str(SOURCE_DIR / "rsa_recovery_cli.c"),
        str(SOURCE_DIR / "rsa_openssl.c"),
        "-o",
        str(output_path),
        "-lcrypto",
    ]
    completed = run_command(command, timeout=60)
    require_success(completed, "Compiling the OpenSSL recovery adapter")


def generate_rsa_public_data(recovery_cli: Path) -> dict[str, int]:
    completed = run_command([str(recovery_cli), "generate"], timeout=60)
    require_success(completed, "Generating and encrypting the educational RSA message")
    values = parse_key_value_output(completed.stdout)

    required = {"STATUS", "N", "E", "MESSAGE", "CIPHERTEXT"}
    missing = required.difference(values)
    if missing:
        raise IntegrationError(
            f"RSA generator output is missing {sorted(missing)}.\n{completed.stdout}"
        )
    if values["STATUS"] != "OK":
        raise IntegrationError(f"RSA generator reported failure: {completed.stdout}")

    data = {key: int(values[key], 10) for key in required if key != "STATUS"}
    n = data["N"]
    if n < 9 or n % 2 == 0 or n > (1 << 63) - 1:
        raise IntegrationError(f"Generated modulus is outside the Fermat range: {n}")
    if not (0 <= data["MESSAGE"] < n and 0 <= data["CIPHERTEXT"] < n):
        raise IntegrationError("Generated message/ciphertext is outside [0, N-1].")
    return data


def run_mpi_factorization(n: int) -> tuple[int, int, str]:
    if not MPI_EXE.is_file():
        raise IntegrationError(
            f"MPI executable not found: {MPI_EXE}. Build it locally before running integration."
        )
    if MPIEXEC is None:
        raise IntegrationError("mpirun/mpiexec not found. Install MPI or set MPIEXEC.")
    if MPI_PROCESSES < 1:
        raise IntegrationError("RSA_MPI_PROCESSES must be at least 1.")

    command = [
        MPIEXEC,
        "-np",
        str(MPI_PROCESSES),
        str(MPI_EXE),
        str(n),
        str(MAX_CANDIDATES),
        str(MPI_BATCH_SIZE),
    ]
    completed = run_command(command, env=mpi_environment())
    require_success(completed, "MPI Fermat factorization")
    fields = parse_factor_table(completed.stdout)
    if fields["Status"] != "FOUND":
        raise IntegrationError(
            f"MPI did not factor the generated modulus.\n{completed.stdout}\n{completed.stderr}"
        )
    if int(fields["Modulus (N)"]) != n:
        raise IntegrationError("MPI returned a result for a different modulus.")

    p = int(fields["Factor p"], 10)
    q = int(fields["Factor q"], 10)
    if p <= 1 or q <= 1 or p * q != n:
        raise IntegrationError(f"MPI factors do not multiply to N: p={p}, q={q}, N={n}")
    return p, q, completed.stdout


def run_cuda_factorization(n: int) -> tuple[int, int, str]:
    if not CUDA_EXE.is_file():
        raise IntegrationError(
            f"CUDA executable not found: {CUDA_EXE}. Build it locally before running integration."
        )
    if MAX_CANDIDATES < 1 or CUDA_THREADS < 1 or CUDA_BLOCKS < 0:
        raise IntegrationError("CUDA launch and candidate-budget settings are invalid.")

    command = [
        str(CUDA_EXE),
        str(n),
        str(MAX_CANDIDATES),
        str(CUDA_THREADS),
        str(CUDA_BLOCKS),
    ]
    completed = run_command(command)
    require_success(completed, "CUDA Fermat factorization")
    fields = parse_factor_table(completed.stdout)
    if fields["Status"] != "FOUND":
        raise IntegrationError(
            f"CUDA did not factor the generated modulus.\n{completed.stdout}\n{completed.stderr}"
        )
    if int(fields["Modulus (N)"]) != n:
        raise IntegrationError("CUDA returned a result for a different modulus.")

    p = int(fields["Factor p"], 10)
    q = int(fields["Factor q"], 10)
    if p <= 1 or q <= 1 or p * q != n:
        raise IntegrationError(f"CUDA factors do not multiply to N: p={p}, q={q}, N={n}")
    return p, q, completed.stdout


def verify_rsa_recovery(
    recovery_cli: Path, data: dict[str, int], p: int, q: int, label: str
) -> str:
    command = [
        str(recovery_cli),
        "recover",
        str(data["N"]),
        str(data["E"]),
        str(data["CIPHERTEXT"]),
        str(data["MESSAGE"]),
        str(p),
        str(q),
    ]
    completed = run_command(command, timeout=60)
    require_success(completed, f"OpenSSL private-key recovery using {label} factors")
    values = parse_key_value_output(completed.stdout)

    if values.get("FACTORS_AND_PRIVATE_KEY") != "PASS":
        raise IntegrationError(
            f"OpenSSL did not validate/reconstruct the private key for {label}.\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    if values.get("DECRYPTION_MATCH") != "PASS":
        raise IntegrationError(
            f"Decryption did not recover the original message for {label}.\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    if int(values.get("RECOVERED_MESSAGE", "-1"), 10) != data["MESSAGE"]:
        raise IntegrationError(f"Recovered plaintext mismatch for {label}.")
    return completed.stdout


def main() -> int:
    log_lines: list[str] = []

    def record(message: str) -> None:
        print(message)
        log_lines.append(message)

    try:
        with tempfile.TemporaryDirectory(prefix="rsa-integration-") as temporary_dir:
            recovery_cli = Path(temporary_dir) / "rsa_recovery_cli"

            record("[1/5] Build OpenSSL recovery adapter: PASS")
            compile_recovery_cli(recovery_cli)

            data = generate_rsa_public_data(recovery_cli)
            record("[2/5] Generate RSA public data and encrypt plaintext: PASS")
            record(f"      N={data['N']}")
            record(f"      e={data['E']}")
            record(f"      plaintext={data['MESSAGE']}")
            record(f"      ciphertext={data['CIPHERTEXT']}")

            mpi_p, mpi_q, mpi_output = run_mpi_factorization(data["N"])
            record(f"[3/5] MPI factorization: PASS (p={mpi_p}, q={mpi_q})")
            mpi_recovery = verify_rsa_recovery(
                recovery_cli, data, mpi_p, mpi_q, "MPI"
            )
            record("      OpenSSL private-key reconstruction + decryption: PASS")

            cuda_p, cuda_q, cuda_output = run_cuda_factorization(data["N"])
            record(f"[4/5] CUDA factorization: PASS (p={cuda_p}, q={cuda_q})")
            cuda_recovery = verify_rsa_recovery(
                recovery_cli, data, cuda_p, cuda_q, "CUDA"
            )
            record("      OpenSSL private-key reconstruction + decryption: PASS")

            if {mpi_p, mpi_q} != {cuda_p, cuda_q}:
                raise IntegrationError(
                    "MPI and CUDA returned different factor pairs for the same modulus."
                )
            record("[5/5] MPI/CUDA factor agreement: PASS")
            record("RESULT: RSA recovery integration PASS")

            log_lines.extend([
                "",
                "--- MPI factorizer output ---",
                mpi_output.rstrip(),
                "",
                "--- MPI RSA recovery output ---",
                mpi_recovery.rstrip(),
                "",
                "--- CUDA factorizer output ---",
                cuda_output.rstrip(),
                "",
                "--- CUDA RSA recovery output ---",
                cuda_recovery.rstrip(),
            ])

        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        print(f"Log: {LOG_PATH.relative_to(ROOT)}")
        return 0

    except (IntegrationError, OSError, ValueError) as error:
        record(f"RESULT: RSA recovery integration FAIL: {error}")
        try:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
            print(f"Log: {LOG_PATH.relative_to(ROOT)}")
        except OSError as log_error:
            print(f"WARNING: Could not write integration log: {log_error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
