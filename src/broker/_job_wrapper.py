from __future__ import annotations

"""Subprocess wrapper that captures exit code to a sentinel file.

Dashboard-launched jobs run detached from the dashboard process, so we
can't call ``Popen.poll()`` across a Streamlit reload. Instead, the job
manager spawns this wrapper which runs the real target and writes the
exit code to a file when done. The dashboard reads that file on each
refresh to know whether a job finished and with what status.

Usage::

    python -m src.broker._job_wrapper <log_path> <sentinel_path> <cmd...>

Output (stdout+stderr) streams to ``log_path``. On exit, the sentinel file
contains a single integer (the subprocess return code, or 255 if the
subprocess raised). The sentinel is written atomically via tmp+rename so
the dashboard never sees a half-written file.
"""

import os
import subprocess
import sys
from pathlib import Path


def _write_sentinel(sentinel_path: str, rc: int) -> None:
    # Atomic rename so concurrent readers never see a partial value.
    p = Path(sentinel_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(str(rc))
    os.replace(tmp, p)


def main() -> int:
    if len(sys.argv) < 4:
        sys.stderr.write(
            "Usage: python -m src.broker._job_wrapper <log_path> <sentinel_path> <cmd...>\n"
        )
        return 2

    log_path = sys.argv[1]
    sentinel_path = sys.argv[2]
    args = sys.argv[3:]

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    Path(sentinel_path).parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(log_path, "ab") as lf:
            rc = subprocess.call(args, stdout=lf, stderr=lf)
    except Exception as exc:  # noqa: BLE001 — we capture to sentinel regardless
        with open(log_path, "a") as lf:
            lf.write(f"\n_job_wrapper raised: {type(exc).__name__}: {exc}\n")
        rc = 255

    _write_sentinel(sentinel_path, rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
