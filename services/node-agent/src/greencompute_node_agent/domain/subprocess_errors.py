"""Error text for a command that failed, without the command line.

str() of subprocess.TimeoutExpired or CalledProcessError is the whole argv,
and a pod's or model's `docker run` argv holds every `-e VAR=value`: the
renter's environment and secrets, HF_TOKEN, AUTHORIZED_KEYS. That text became
the deployment's last_error, its event and webhook (external review, Nov
2026: a first pull of a large image can pass the 600 s timeout). So the text
says what timed out or failed, and for a failure only the command's stderr.
"""
from __future__ import annotations

import subprocess

_MAX_STDERR = 2000


def describe_failure(exc: BaseException, what: str) -> str:
    """`what` (e.g. "docker run") timed out / wasn't found / failed: never argv."""
    if isinstance(exc, subprocess.TimeoutExpired):
        return f"{what} timed out after {int(exc.timeout)}s"
    if isinstance(exc, FileNotFoundError):
        return f"{what}: {exc.filename or 'the program'} not found"
    if isinstance(exc, subprocess.CalledProcessError):
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        stderr = stderr.strip()[-_MAX_STDERR:]
        return f"{what} failed with exit status {exc.returncode}" + (f": {stderr}" if stderr else "")
    return f"{what} failed ({type(exc).__name__})"
