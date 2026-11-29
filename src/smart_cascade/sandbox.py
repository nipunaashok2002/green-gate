"""Execution-based programmatic judge.

Runs candidate code against hidden tests in an isolated Python subprocess with
a hard time limit. Error messages are sanitised before they are ever shown to a
model so that hidden test values cannot leak (paper, Sec. III-D):

* AssertionError -> generic "hidden test failed" message, no values.
* Other exceptions -> exception type + short generic description only.

The full raw traceback is still returned separately (``raw_traceback``) because
the *Standard Cascade* forwards it, which is exactly the trajectory bloat the
Smart Cascade removes.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass

GENERIC_DESCRIPTIONS = {
    "SyntaxError": "the code is not valid Python syntax",
    "IndentationError": "the code has inconsistent or invalid indentation",
    "NameError": "a variable or function is used before it is defined",
    "ImportError": "a module or name could not be imported",
    "ModuleNotFoundError": "a module could not be found",
    "TypeError": "an operation was applied to a value of the wrong type",
    "ValueError": "a function received a value of the right type but invalid content",
    "IndexError": "a sequence index is out of range",
    "KeyError": "a dictionary key was not found",
    "AttributeError": "an attribute or method does not exist on the object",
    "ZeroDivisionError": "a division or modulo by zero occurred",
    "RecursionError": "maximum recursion depth was exceeded",
    "TimeoutError": "execution exceeded the time limit (possible infinite loop)",
    "AssertionError": "a hidden test case failed: the output did not match the expected result",
}

_EXC_LINE = re.compile(r"^(\w+(?:Error|Exception|Exit|Interrupt))(?::\s*(.*))?$")


@dataclass
class JudgeResult:
    passed: bool
    error_type: str | None = None
    sanitized_error: str | None = None   # safe to show to a model
    raw_traceback: str | None = None     # full trace (Standard Cascade only)
    runtime_s: float = 0.0


def _parse_error_type(stderr: str) -> str:
    for line in reversed(stderr.strip().splitlines()):
        m = _EXC_LINE.match(line.strip())
        if m:
            return m.group(1)
    return "RuntimeError"


def sanitize(error_type: str) -> str:
    desc = GENERIC_DESCRIPTIONS.get(error_type, "the program raised an exception at runtime")
    return f"{error_type}: {desc}"


def strip_assert_values(raw: str) -> str:
    """Remove literal values from assertion lines so raw tracebacks don't leak tests."""
    out = []
    prev_hidden = False
    for line in raw.splitlines():
        if prev_hidden and re.fullmatch(r"\s*[\^~]+\s*", line):
            continue  # caret markers would reveal the hidden expression's width
        prev_hidden = False
        if line.strip().startswith("assert "):
            out.append(re.sub(r"assert .*", "assert <hidden test>", line))
            prev_hidden = True
        elif line.startswith("AssertionError"):
            out.append("AssertionError")
        else:
            out.append(line)
    return "\n".join(out)


def run_tests(code: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> JudgeResult:
    """Execute ``code`` + ``test_code`` + ``check(entry_point)`` in a subprocess."""
    import time

    program = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "candidate.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", path],
                capture_output=True, text=True, timeout=timeout_s, cwd=td,
            )
        except subprocess.TimeoutExpired:
            return JudgeResult(False, "TimeoutError", sanitize("TimeoutError"),
                               "TimeoutError: execution exceeded the time limit",
                               time.perf_counter() - t0)
        dt = time.perf_counter() - t0
    if proc.returncode == 0:
        return JudgeResult(True, runtime_s=dt)
    raw = proc.stderr.replace(path, "candidate.py")
    etype = _parse_error_type(raw)
    return JudgeResult(False, etype, sanitize(etype), strip_assert_values(raw), dt)
