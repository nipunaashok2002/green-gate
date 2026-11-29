"""Evaluation statistics: Pass@1 with t-distribution CI, paired t-test, cost tables."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def accuracy_ci(passed: pd.Series, conf: float = 0.95) -> tuple[float, float, float]:
    """Pass@1 (greedy, n=1) and its t-distribution confidence interval (paper, Table I)."""
    x = passed.astype(float).to_numpy()
    n, m = len(x), x.mean()
    if n < 2:
        return m, m, m
    se = x.std(ddof=1) / math.sqrt(n)
    h = stats.t.ppf((1 + conf) / 2, n - 1) * se
    return m, max(0.0, m - h), min(1.0, m + h)


def summarize(df: pd.DataFrame, cost_col: str = "btokens_total") -> pd.DataFrame:
    rows = []
    for policy, g in df.groupby("policy", sort=False):
        acc, lo, hi = accuracy_ci(g["passed"])
        n_ok = int(g["passed"].sum())
        rows.append({
            "Policy": policy,
            "Tasks": len(g),
            "Pass@1 (%)": 100 * acc,
            "95% CI": f"[{100*lo:.1f}%, {100*hi:.1f}%]",
            "Escalation rate (%)": 100 * g["escalated"].mean(),
            "Recovered after escalation": int((g["escalated"] & g["passed"]).sum()),
            "Mean escalation input tokens": g.loc[g["escalated"], "escalation_input_tokens"].mean()
                if g["escalated"].any() else 0.0,
            "Mean refinement output tokens": g.loc[g["escalated"], "refinement_output_tokens"].mean()
                if g["escalated"].any() else 0.0,
            f"Mean cost ({cost_col})": g[cost_col].mean(),
            "Cost per correct task": g[cost_col].sum() / n_ok if n_ok else float("nan"),
            "Mean latency (s)": g["latency_s"].mean(),
        })
    return pd.DataFrame(rows)


def paired_test(df: pd.DataFrame, a: str, b: str, col: str) -> dict:
    """Paired t-test (and Wilcoxon as a robustness check) of ``col`` between two policies."""
    pa = df[df.policy == a].set_index("task_id")[col]
    pb = df[df.policy == b].set_index("task_id")[col]
    idx = pa.index.intersection(pb.index)
    pa, pb = pa.loc[idx], pb.loc[idx]
    t = stats.ttest_rel(pa, pb)
    try:
        w = stats.wilcoxon(pa, pb).pvalue
    except ValueError:
        w = float("nan")
    red = 100 * (pa.mean() - pb.mean()) / pa.mean() if pa.mean() else float("nan")
    return {"metric": col, "A": a, "B": b, "mean_A": pa.mean(), "mean_B": pb.mean(),
            "reduction_%": red, "t": float(t.statistic), "p_ttest": float(t.pvalue),
            "p_wilcoxon": float(w), "n": len(idx)}


def mcnemar(df: pd.DataFrame, a: str, b: str) -> dict:
    """Exact McNemar test on paired pass/fail outcomes (accuracy difference)."""
    pa = df[df.policy == a].set_index("task_id")["passed"]
    pb = df[df.policy == b].set_index("task_id")["passed"]
    idx = pa.index.intersection(pb.index)
    pa, pb = pa.loc[idx].astype(bool), pb.loc[idx].astype(bool)
    b01 = int((~pa & pb).sum())
    b10 = int((pa & ~pb).sum())
    p = stats.binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if (b01 + b10) else 1.0
    return {"A": a, "B": b, "only_B_solved": b01, "only_A_solved": b10, "p_exact": float(p)}


def np_safe(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o
