import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd  # noqa: E402

from smart_cascade import Baseline, CascadeConfig, SmartCascade, StandardCascade, run_tests  # noqa: E402
from smart_cascade.demo_tasks import DEMO_TASKS, demo_task, make_mock_backends  # noqa: E402
from smart_cascade.metrics import accuracy_ci, summarize  # noqa: E402
from smart_cascade.prompts import extract_code  # noqa: E402

TEST = "def check(f):\n    assert f(2) == 4\n    assert f(3) == 9\n"


def test_judge_pass():
    assert run_tests("def sq(x):\n    return x*x", TEST, "sq").passed


def test_judge_assert_is_sanitized():
    r = run_tests("def sq(x):\n    return x+x", TEST, "sq")
    assert not r.passed and r.error_type == "AssertionError"
    assert "== 9" not in r.sanitized_error and "== 9" not in r.raw_traceback


def test_judge_syntax_and_name_errors():
    assert run_tests("def sq(x)\n    return x*x", TEST, "sq").error_type == "SyntaxError"
    assert run_tests("def sq(x):\n    return y*y", TEST, "sq").error_type == "NameError"


def test_judge_timeout():
    r = run_tests("def sq(x):\n    while True: pass", TEST, "sq", timeout_s=1)
    assert r.error_type == "TimeoutError"


def test_extract_code_body_only():
    prompt = "def sq(x):\n    \"\"\"square\"\"\"\n"
    code = extract_code("```python\nreturn x*x\n```", prompt, "sq")
    assert run_tests(code, TEST, "sq").passed


def test_smart_sends_less_context_than_standard():
    cheap, exp = make_mock_backends()
    cfg = CascadeConfig()
    for key in DEMO_TASKS:
        t = demo_task(key)
        std, smt = StandardCascade(cheap, exp, cfg).run(t), SmartCascade(cheap, exp, cfg).run(t)
        assert std.passed and smt.passed
        if smt.escalated:
            assert smt.escalation_input_tokens < std.escalation_input_tokens
            summary = [s for s in smt.steps if s.stage == "summary"][0]
            assert summary.output_tokens <= cfg.budgets.summary


def test_adaptive_budget():
    cfg = CascadeConfig(adaptive_summary=True)
    assert cfg.summary_budget_for("SyntaxError") < cfg.summary_budget_for("AssertionError")
    assert CascadeConfig().summary_budget_for("AssertionError") == 32


def test_summary_table():
    cheap, exp = make_mock_backends()
    cfg = CascadeConfig()
    rows = [p.run(demo_task(k)).to_row(cfg) for k in DEMO_TASKS
            for p in (Baseline(exp, cfg), StandardCascade(cheap, exp, cfg), SmartCascade(cheap, exp, cfg))]
    s = summarize(pd.DataFrame(rows))
    assert set(s.Policy) == {"Baseline", "Standard Cascade", "Smart Cascade"}
    m, lo, hi = accuracy_ci(pd.Series([1, 0, 1, 1]))
    assert lo <= m <= hi
