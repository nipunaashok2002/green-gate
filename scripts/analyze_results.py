#!/usr/bin/env python
"""Phase 3 – turn a benchmark run into tables, statistical tests and figures.

python scripts/analyze_results.py --run results/humaneval_hf
Outputs (inside the run folder): summary.csv, summary.md, stats.json, figures/*.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as st  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from smart_cascade.metrics import accuracy_ci, mcnemar, np_safe, paired_test, summarize  # noqa: E402

# Validated categorical slots 1-3 (all-pairs safe), fixed per policy
COLORS = {"Smart Cascade": "#2a78d6", "Standard Cascade": "#eb6834", "Baseline": "#1baf7a"}
ORDER = ["Baseline", "Standard Cascade", "Smart Cascade"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def style(ax, title, ylabel=None, xlabel=None):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_accuracy(df, out):
    pols = [p for p in ORDER if p in df.policy.unique()]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for i, p in enumerate(pols):
        m, lo, hi = accuracy_ci(df[df.policy == p].passed)
        ax.bar(i, 100 * m, width=0.55, color=COLORS[p], edgecolor="white", linewidth=2)
        ax.errorbar(i, 100 * m, yerr=[[100 * (m - lo)], [100 * (hi - m)]], color=INK, capsize=5, lw=1.2)
        ax.text(i, 100 * hi + 2, f"{100*m:.1f}%", ha="center", color=INK, fontsize=10)
    ax.set_xticks(range(len(pols)), pols)
    ax.set_ylim(0, 100)
    style(ax, "Pass@1 with 95% CI (t-distribution)", "Accuracy (%)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "accuracy_ci.png"), dpi=160); plt.close(fig)


def fig_refinement_tokens(df, out):
    esc = df[df.escalated & df.policy.isin(["Standard Cascade", "Smart Cascade"])]
    if esc.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, title in [(axes[0], "escalation_input_tokens", "Escalation input tokens (context sent to 7B)"),
                           (axes[1], "refinement_output_tokens", "Refinement output tokens (Table II)")]:
        data = [esc[esc.policy == p][col] for p in ["Standard Cascade", "Smart Cascade"]]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, medianprops={"color": INK})
        for patch, p in zip(bp["boxes"], ["Standard Cascade", "Smart Cascade"]):
            patch.set_facecolor(COLORS[p]); patch.set_alpha(0.85); patch.set_edgecolor("white")
        ax.set_xticks([1, 2], ["Standard Cascade", "Smart Cascade"])
        top = max(d.max() for d in data if len(d))
        for i, d in enumerate(data, 1):
            if len(d):
                ax.text(i, d.max() + top * 0.03, f"mean {d.mean():.0f}", ha="center", color=MUTED, fontsize=9)
        ax.set_ylim(0, top * 1.15)
        style(ax, title, "Tokens per escalated task")
    fig.tight_layout(); fig.savefig(os.path.join(out, "refinement_tokens.png"), dpi=160); plt.close(fig)


def fig_cost_density(df, out, col):
    fig, ax = plt.subplots(figsize=(7, 4))
    for p in ["Standard Cascade", "Smart Cascade"]:
        x = df[df.policy == p][col].to_numpy()
        if len(x) < 3 or np.std(x) == 0:
            continue
        kde = st.gaussian_kde(x)
        xs = np.linspace(0, df[col].max() * 1.1, 400)
        ax.plot(xs, kde(xs), color=COLORS[p], lw=2, label=f"{p} (mean {x.mean():.0f})")
        ax.fill_between(xs, kde(xs), color=COLORS[p], alpha=0.12)
    ax.legend(frameon=False)
    style(ax, "Density of per-task compute economy (Fig. 8)", "Density", "B-Tokens per task")
    fig.tight_layout(); fig.savefig(os.path.join(out, "compute_density.png"), dpi=160); plt.close(fig)


def fig_cost_per_correct(df, out, col):
    pols = [p for p in ORDER if p in df.policy.unique()]
    vals = []
    for p in pols:
        g = df[df.policy == p]
        vals.append(g[col].sum() / max(1, g.passed.sum()))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.barh(range(len(pols)), vals, color=[COLORS[p] for p in pols], height=0.55, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v, i, f"  {v:,.0f}", va="center", color=INK)
    ax.set_yticks(range(len(pols)), pols)
    style(ax, "Compute cost per correct task (Fig. 7)", xlabel="B-Tokens / solved task")
    ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "cost_per_correct.png"), dpi=160); plt.close(fig)


def fig_error_types(df, out):
    g = df[(df.policy == "Smart Cascade") & df.escalated]
    if g.empty:
        return
    counts = g.first_error_type.fillna("Unknown").value_counts()
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(counts) + 1.2))
    ax.barh(range(len(counts)), counts.values, color="#2a78d6", height=0.6, edgecolor="white")
    ax.set_yticks(range(len(counts)), counts.index); ax.invert_yaxis()
    for i, v in enumerate(counts.values):
        ax.text(v, i, f"  {v} ({100*v/counts.sum():.0f}%)", va="center", color=INK, fontsize=9)
    style(ax, "Why the cheap model failed (escalated tasks)", xlabel="Tasks")
    ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "error_types.png"), dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cost", default="btokens_total", choices=["btokens_total", "btokens_output"],
                    help="B-Token definition: input+output tokens (default) or output tokens only")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.run, "results.csv"))
    df["passed"] = df.passed.astype(bool); df["escalated"] = df.escalated.astype(bool)
    figs = os.path.join(a.run, "figures"); os.makedirs(figs, exist_ok=True)

    summ = summarize(df, a.cost)
    summ["Policy"] = pd.Categorical(summ.Policy, [p for p in ORDER if p in set(summ.Policy)], ordered=True)
    summ = summ.sort_values("Policy")
    summ.to_csv(os.path.join(a.run, "summary.csv"), index=False)

    tests = {}
    pols = set(df.policy)
    if {"Standard Cascade", "Smart Cascade"} <= pols:
        tests["cost_total"] = paired_test(df, "Standard Cascade", "Smart Cascade", "btokens_total")
        tests["cost_output"] = paired_test(df, "Standard Cascade", "Smart Cascade", "btokens_output")
        tests["latency"] = paired_test(df, "Standard Cascade", "Smart Cascade", "latency_s")
        esc = df[df.escalated]
        tests["escalation_input_tokens"] = paired_test(esc, "Standard Cascade", "Smart Cascade", "escalation_input_tokens")
        tests["refinement_output_tokens"] = paired_test(esc, "Standard Cascade", "Smart Cascade", "refinement_output_tokens")
        tests["accuracy_mcnemar"] = mcnemar(df, "Standard Cascade", "Smart Cascade")
    if {"Baseline", "Smart Cascade"} <= pols:
        tests["accuracy_vs_baseline_mcnemar"] = mcnemar(df, "Baseline", "Smart Cascade")
    with open(os.path.join(a.run, "stats.json"), "w") as f:
        json.dump(tests, f, indent=2, default=np_safe)

    with open(os.path.join(a.run, "summary.md"), "w") as f:
        f.write(f"# Benchmark summary – `{a.run}`\n\nCost metric: `{a.cost}`\n\n")
        f.write(summ.to_markdown(index=False, floatfmt=".2f"))
        f.write("\n\n## Statistical tests (Standard vs Smart)\n\n")
        for k, v in tests.items():
            f.write(f"- **{k}**: " + ", ".join(f"{kk}={np_safe(vv):.4g}" if isinstance(vv, (int, float, np.number))
                                               else f"{kk}={vv}" for kk, vv in v.items()) + "\n")

    fig_accuracy(df, figs); fig_refinement_tokens(df, figs); fig_cost_density(df, figs, a.cost)
    fig_cost_per_correct(df, figs, a.cost); fig_error_types(df, figs)
    print(summ.to_string(index=False))
    print(json.dumps(tests, indent=2, default=np_safe))
    print(f"\nWrote summary.md, stats.json and figures/ in {a.run}")


if __name__ == "__main__":
    main()
