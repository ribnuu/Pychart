# runner/run_tests.py
from __future__ import annotations

import os
import sys
import tempfile
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class TestResult:
    ok: bool
    return_code: int
    stdout: str
    stderr: str
    timeout: bool
    workdir: str


def run_pytest(
    user_code: str,
    tests_dir: str | Path,
    timeout_sec: float = 8.0,
) -> TestResult:
    """
    Creates a temp workspace:
      - writes user_code to solution.py
      - copies tests into temp workspace
      - runs pytest
    """
    tests_dir = Path(tests_dir)
    if not tests_dir.exists():
        raise FileNotFoundError(f"tests_dir not found: {tests_dir}")

    with tempfile.TemporaryDirectory(prefix="debug_tutor_tests_") as td:
        td_path = Path(td)

        # Write solution file expected by tests (customize name if your tests expect a different file)
        (td_path / "solution.py").write_text(user_code + "\n", encoding="utf-8")

        # Copy tests folder into temp workspace
        dst_tests = td_path / "tests"
        dst_tests.mkdir(parents=True, exist_ok=True)

        for p in tests_dir.rglob("*"):
            rel = p.relative_to(tests_dir)
            outp = dst_tests / rel
            if p.is_dir():
                outp.mkdir(parents=True, exist_ok=True)
            else:
                outp.parent.mkdir(parents=True, exist_ok=True)
                outp.write_bytes(p.read_bytes())

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        try:
            p = subprocess.run(
                [sys.executable, "-m", "pytest", "-q"],
                cwd=str(td_path),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return TestResult(
                ok=(p.returncode == 0),
                return_code=p.returncode,
                stdout=p.stdout or "",
                stderr=p.stderr or "",
                timeout=False,
                workdir=str(td_path),
            )
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or "")
            err = (e.stderr or "")
            return TestResult(
                ok=False,
                return_code=124,
                stdout=out,
                stderr=err + "\n[Timeout] Pytest exceeded time limit.",
                timeout=True,
                workdir=str(td_path),
            )
