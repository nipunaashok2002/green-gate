"""Agent policies compared in the study.

* ``Baseline``        – expensive model only, single pass.
* ``StandardCascade`` – cheap model first; on failure the FULL failed trajectory
                        (task + failed code + raw traceback) goes to the expensive model.
* ``SmartCascade``    – cheap model first; on failure the cheap model compresses the
                        failure into a <=32-token diagnosis, and the expensive model
                        receives only task + diagnosis (trajectory reduction), all under
                        stage-wise token budgets (token optimisation).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import prompts as P
from .backends import Backend
from .config import CascadeConfig
from .sandbox import run_tests


@dataclass
class Task:
    task_id: str
    prompt: str
    test: str
    entry_point: str


@dataclass
class Step:
    stage: str               # first_attempt | summary | escalation | baseline
    model: str
    tier: str                # cheap | expensive
    input_tokens: int
    output_tokens: int
    latency_s: float
    prompt: str
    output: str
    code: str | None = None
    passed: bool | None = None
    error_type: str | None = None
    error: str | None = None


@dataclass
class TaskTrace:
    task_id: str
    policy: str
    passed: bool = False
    escalated: bool = False
    first_error_type: str | None = None
    steps: list[Step] = field(default_factory=list)
    final_code: str = ""

    # --- token / cost accounting --------------------------------------------
    def _sum(self, tier: str, attr: str) -> int:
        return sum(getattr(s, attr) for s in self.steps if s.tier == tier)

    def tokens(self, tier: str, kind: str = "total") -> int:
        if kind == "input":
            return self._sum(tier, "input_tokens")
        if kind == "output":
            return self._sum(tier, "output_tokens")
        return self._sum(tier, "input_tokens") + self._sum(tier, "output_tokens")

    def btokens(self, w_cheap: float, w_exp: float, kind: str = "total") -> float:
        """Eq. (1): C_i = T_cheap(i)*W_cheap + T_exp(i)*W_exp."""
        return self.tokens("cheap", kind) * w_cheap + self.tokens("expensive", kind) * w_exp

    @property
    def latency_s(self) -> float:
        return sum(s.latency_s for s in self.steps)

    @property
    def escalation_input_tokens(self) -> int:
        return sum(s.input_tokens for s in self.steps if s.stage == "escalation")

    @property
    def refinement_output_tokens(self) -> int:
        """Tokens generated in the recovery phase (summary + escalation) – Table II."""
        return sum(s.output_tokens for s in self.steps if s.stage in ("summary", "escalation"))

    def to_row(self, cfg: CascadeConfig) -> dict:
        w = cfg.weights
        return {
            "task_id": self.task_id, "policy": self.policy, "passed": self.passed,
            "escalated": self.escalated, "first_error_type": self.first_error_type,
            "cheap_in": self.tokens("cheap", "input"), "cheap_out": self.tokens("cheap", "output"),
            "exp_in": self.tokens("expensive", "input"), "exp_out": self.tokens("expensive", "output"),
            "escalation_input_tokens": self.escalation_input_tokens,
            "refinement_output_tokens": self.refinement_output_tokens,
            "btokens_total": self.btokens(w.cheap, w.expensive, "total"),
            "btokens_output": self.btokens(w.cheap, w.expensive, "output"),
            "latency_s": self.latency_s,
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d["latency_s"] = self.latency_s
        return d


def _attempt(trace: TaskTrace, backend: Backend, tier: str, stage: str, prompt: str,
             budget: int, task: Task, cfg: CascadeConfig) -> Step:
    g = backend.generate(prompt, budget)
    code = P.extract_code(g.text, task.prompt, task.entry_point)
    j = run_tests(code, task.test, task.entry_point, cfg.exec_timeout_s)
    step = Step(stage, backend.name, tier, g.input_tokens, g.output_tokens, g.latency_s,
                prompt, g.text, code, j.passed, j.error_type, None)
    step._judge = j  # type: ignore[attr-defined]  (kept off the serialised trace)
    trace.steps.append(step)
    return step


class Baseline:
    name = "Baseline"

    def __init__(self, expensive: Backend, cfg: CascadeConfig | None = None):
        self.exp, self.cfg = expensive, cfg or CascadeConfig()

    def run(self, task: Task) -> TaskTrace:
        tr = TaskTrace(task.task_id, self.name)
        s = _attempt(tr, self.exp, "expensive", "baseline", P.BASELINE.format(prompt=task.prompt),
                     self.cfg.budgets.baseline, task, self.cfg)
        s.error = s._judge.sanitized_error  # type: ignore[attr-defined]
        tr.passed, tr.final_code, tr.first_error_type = bool(s.passed), s.code or "", s.error_type
        return tr


class _CascadeBase:
    name = "Cascade"

    def __init__(self, cheap: Backend, expensive: Backend, cfg: CascadeConfig | None = None):
        self.cheap, self.exp, self.cfg = cheap, expensive, cfg or CascadeConfig()

    def _first(self, tr: TaskTrace, task: Task) -> Step:
        s = _attempt(tr, self.cheap, "cheap", "first_attempt",
                     P.FIRST_ATTEMPT.format(prompt=task.prompt),
                     self.cfg.budgets.first_attempt, task, self.cfg)
        s.error = s._judge.sanitized_error  # type: ignore[attr-defined]
        tr.first_error_type = s.error_type
        return s

    def _escalation_prompt(self, tr: TaskTrace, task: Task, first: Step) -> str:  # pragma: no cover
        raise NotImplementedError

    def run(self, task: Task) -> TaskTrace:
        tr = TaskTrace(task.task_id, self.name)
        first = self._first(tr, task)
        if first.passed:
            tr.passed, tr.final_code = True, first.code or ""
            return tr
        tr.escalated = True
        esc_prompt = self._escalation_prompt(tr, task, first)
        s = _attempt(tr, self.exp, "expensive", "escalation", esc_prompt,
                     self.cfg.budgets.escalation, task, self.cfg)
        s.error = s._judge.sanitized_error  # type: ignore[attr-defined]
        tr.passed, tr.final_code = bool(s.passed), s.code or ""
        return tr


class StandardCascade(_CascadeBase):
    name = "Standard Cascade"

    def _escalation_prompt(self, tr, task, first):
        raw = first._judge.raw_traceback or first._judge.sanitized_error or ""  # type: ignore[attr-defined]
        return P.STANDARD_ESCALATION.format(prompt=task.prompt, failed_code=first.code,
                                            traceback=raw.strip())


class SmartCascade(_CascadeBase):
    name = "Smart Cascade"

    def _escalation_prompt(self, tr, task, first):
        budget = self.cfg.summary_budget_for(first.error_type)
        sp = P.SUMMARY.format(error=first.error, failed_code=first.code)
        g = self.cheap.generate(sp, budget)
        summary = g.text.strip().replace("```", "")
        tr.steps.append(Step("summary", self.cheap.name, "cheap", g.input_tokens, g.output_tokens,
                             g.latency_s, sp, summary))
        return P.SMART_ESCALATION.format(prompt=task.prompt, summary=summary)


POLICIES = {"baseline": Baseline, "standard": StandardCascade, "smart": SmartCascade}
