# runner/run_code.py
from __future__ import annotations

import os
import re
import sys
import tempfile
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class RunResult:
    ok: bool
    return_code: int
    stdout: str
    stderr: str
    timeout: bool
    exec_path: str


def sanitize_error(stderr: str) -> str:
    """
    Remove temp file paths like:
    File "C:\\Users\\...\\Temp\\debug_tutor_run_xxxxx\\user_code.py", line N
    so UI looks like ChatGPT and doesn't leak local paths.
    """
    if not stderr:
        return ""

    # Remove any traceback "File "...user_code.py", line N" lines
    stderr = re.sub(r'^\s*File ".*?user_code\.py", line \d+.*\n', "", stderr, flags=re.MULTILINE)

    # Optionally remove "Traceback (most recent call last):" line (comment out if you want it)
    # stderr = re.sub(r'^\s*Traceback \(most recent call last\):\n', "", stderr, flags=re.MULTILINE)

    # Remove caret indicator blocks like:
    #   ^^^^^^^
    stderr = re.sub(r"\n\s*\^+\s*\n", "\n", stderr)

    # Clean excessive blank lines
    stderr = re.sub(r"\n{3,}", "\n\n", stderr)

    return stderr.strip()


def run_user_code(
    code: str,
    timeout_sec: float = 3.0,
    workdir: Optional[str] = None,
) -> RunResult:
    """
    Runs user Python code in a separate subprocess, captures stdout/stderr.
    - Writes code to a temp .py file
    - Executes with current python interpreter
    - Kills after timeout_sec
    """
    workdir_path = Path(workdir) if workdir else None

    with tempfile.TemporaryDirectory(prefix="debug_tutor_run_") as td:
        td_path = Path(td)

        script_path = td_path / "user_code.py"
        wrapped = textwrap.dedent(code).strip() + "\n"
        script_path.write_text(wrapped, encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        cwd = str(workdir_path) if workdir_path else str(td_path)

        try:
            p = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )

            stderr_clean = sanitize_error(p.stderr or "")

            return RunResult(
                ok=(p.returncode == 0),
                return_code=p.returncode,
                stdout=p.stdout or "",
                stderr=stderr_clean,
                timeout=False,
                exec_path=str(script_path),
            )

        except subprocess.TimeoutExpired as e:
            out = (e.stdout or "")
            err = (e.stderr or "")
            err = (err + "\n[Timeout] Execution exceeded time limit.").strip()

            return RunResult(
                ok=False,
                return_code=124,
                stdout=out,
                stderr=sanitize_error(err),
                timeout=True,
                exec_path=str(script_path),
            )

        except Exception as e:
            return RunResult(
                ok=False,
                return_code=1,
                stdout="",
                stderr=f"[RunnerError] {type(e).__name__}: {e}",
                timeout=False,
                exec_path=str(script_path),
            )
