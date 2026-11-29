"""Central configuration for the Smart Cascade framework.

Values mirror the experimental setup (also published in):
    N. Ashok, J. George, M. Singh, "An Efficient LLM Agent Framework for Cost
    Optimization through Token Optimization and Trajectory Reduction", IEEE, 2026.
"""
from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Models (Hugging Face ids and their Ollama equivalents)
# ---------------------------------------------------------------------------
CHEAP_MODEL_HF = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
EXPENSIVE_MODEL_HF = "mistralai/Mistral-7B-Instruct-v0.2"

CHEAP_MODEL_OLLAMA = "qwen2.5-coder:1.5b"
EXPENSIVE_MODEL_OLLAMA = "mistral:7b-instruct"


@dataclass
class TokenBudgets:
    """Stage-wise output-token budgets (paper, Sec. III-C)."""

    first_attempt: int = 128     # cheap model, zero-shot first try
    summary: int = 32            # cheap model, failure summarisation
    escalation: int = 384        # expensive model, corrective generation
    baseline: int = 384          # expensive model, single-pass baseline


@dataclass
class CostWeights:
    """Parameter weights (in billions) for the B-Token compute economy, Eq. (1).

    C_i = T_cheap(i) * W_cheap + T_exp(i) * W_exp
    """

    cheap: float = 1.5
    expensive: float = 7.0


@dataclass
class CascadeConfig:
    budgets: TokenBudgets = field(default_factory=TokenBudgets)
    weights: CostWeights = field(default_factory=CostWeights)
    exec_timeout_s: float = 5.0          # sandbox hard limit (paper: 5 s)
    temperature: float = 0.0             # greedy decoding for reproducibility
    # Extension (not evaluated in the paper): adapt the summary budget to the
    # error class instead of a fixed 32 tokens. See docs/phase2_proposal.md.
    adaptive_summary: bool = False
    adaptive_summary_budgets: dict = field(default_factory=lambda: {
        "SyntaxError": 24,
        "IndentationError": 24,
        "NameError": 24,
        "ImportError": 24,
        "TypeError": 32,
        "IndexError": 32,
        "KeyError": 32,
        "ValueError": 32,
        "ZeroDivisionError": 32,
        "AttributeError": 32,
        "AssertionError": 48,   # logic errors need more diagnostic room
        "TimeoutError": 48,
        "RecursionError": 48,
    })

    def summary_budget_for(self, error_type: str | None) -> int:
        if not self.adaptive_summary or not error_type:
            return self.budgets.summary
        return self.adaptive_summary_budgets.get(error_type, self.budgets.summary)
