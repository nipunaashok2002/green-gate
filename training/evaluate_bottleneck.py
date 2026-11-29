"""Evaluate the trained baseline vs Bottleneck-Token Transformer.

Measures, on held-out Python files:
  * quality   – bits per byte (BPB) and perplexity on the 128 target bytes after a 256-byte context
  * memory    – KV-cache entries / MB needed while generating the targets
  * compute   – attention FLOPs while generating the targets
  * latency   – measured ms per generated token with a KV-cache (same weights, different cache size)

Compares, at the SAME memory budget (32 context slots):
  baseline + truncated context (keep the last 32 bytes)   vs   bottleneck (16 learned tokens + last 16 bytes)
and reports the full-context baseline as the quality upper bound.

    python training/evaluate_bottleneck.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import bottleneck_transformer as bt  # noqa: E402

OUT = bt.OUT
FIG = os.path.join(OUT, "figures")
LN2 = math.log(2)
BLUE, ORANGE, GREEN, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e6e5e0"


def load(kind):
    cfg_d = json.load(open(os.path.join(OUT, f"config_{kind}.json")))
    keep = {k: v for k, v in cfg_d.items() if k in bt.Config.__dataclass_fields__}
    params = pickle.load(open(os.path.join(OUT, f"params_{kind}.pkl"), "rb"))
    return bt.Config(**keep), jax.tree_util.tree_map(jnp.asarray, params), cfg_d


def per_window_nll(logits, targets):
    lp = jax.nn.log_softmax(logits, -1)
    return -jnp.take_along_axis(lp, targets[..., None], -1)[..., 0].mean(-1)  # (B,)


def eval_baseline(params, cfg, wins, mem):
    """Baseline sees only the last `mem` context bytes, then predicts the target bytes."""
    P, S = cfg.ctx_len, cfg.tgt_len

    @jax.jit
    def f(w):
        x = w[:, P - mem:P + S]
        T = x.shape[1]
        logits = bt.forward(params, cfg, params["emb"][x], jnp.arange(T, dtype=jnp.float32), bt.causal_mask(T))
        return per_window_nll(logits[:, mem:mem + S], w[:, P + 1:P + S + 1])
    return np.concatenate([np.asarray(f(jnp.asarray(wins[i:i + 32]))) for i in range(0, len(wins), 32)])


def eval_bottleneck(params, cfg, wins):
    P, K, S = cfg.ctx_len, cfg.n_bottleneck, cfg.tgt_len
    mask = bt.bottleneck_mask(cfg)

    @jax.jit
    def f(w):
        x, pos, m = bt.bottleneck_inputs(params, cfg, w, mask)
        logits = bt.forward(params, cfg, x, pos, m)
        return per_window_nll(logits[:, P + K:P + K + S], w[:, P + 1:P + S + 1])
    return np.concatenate([np.asarray(f(jnp.asarray(wins[i:i + 32]))) for i in range(0, len(wins), 32)])


# ---------------------------------------------------------------------------
# KV-cache decoding for latency (cost depends only on cache size, so the same weights are used)
# ---------------------------------------------------------------------------
def make_decoder(params, cfg, mem, batch):
    d, H, L = cfg.d_model, cfg.n_heads, cfg.n_layers
    dh, S = d // H, cfg.tgt_len
    size = mem + S

    def step(carry, t):
        kc, vc, tok = carry
        h = params["emb"][tok][:, None, :]                       # (B,1,d)
        pos = jnp.asarray([mem + t], jnp.float32)
        valid = jnp.arange(size) <= mem + t
        new_k, new_v = [], []
        for l, blk in enumerate(params["blocks"]):
            a = bt.layer_norm(h, blk["ln1"]) @ blk["wqkv"]
            q, k, v = (z.reshape(batch, 1, H, dh).transpose(0, 2, 1, 3) for z in jnp.split(a, 3, -1))
            q, k = bt.rope(q, pos), bt.rope(k, pos)
            kl = jax.lax.dynamic_update_slice(kc[l], k, (0, 0, mem + t, 0))
            vl = jax.lax.dynamic_update_slice(vc[l], v, (0, 0, mem + t, 0))
            att = (q @ kl.transpose(0, 1, 3, 2)) / math.sqrt(dh)
            att = jnp.where(valid[None, None, None], att, -1e9)
            o = (jax.nn.softmax(att, -1) @ vl).transpose(0, 2, 1, 3).reshape(batch, 1, d)
            h = h + o @ blk["wo"]
            h = h + jax.nn.gelu(bt.layer_norm(h, blk["ln2"]) @ blk["w1"] + blk["b1"]) @ blk["w2"] + blk["b2"]
            new_k.append(kl); new_v.append(vl)
        logits = bt.layer_norm(h, params["ln_f"]) @ params["emb"].T
        return (jnp.stack(new_k), jnp.stack(new_v), jnp.argmax(logits[:, 0], -1)), None

    @jax.jit
    def run(kc, vc, tok):
        (kc, vc, tok), _ = jax.lax.scan(step, (kc, vc, tok), jnp.arange(S))
        return tok

    kc = jnp.asarray(np.random.default_rng(0).normal(size=(L, batch, H, size, dh)), jnp.float32) * 0.1
    vc = kc * 0.5
    tok = jnp.zeros((batch,), jnp.int32)
    return run, kc, vc, tok


def time_decode(params, cfg, mem, batch=8, reps=7):
    run, kc, vc, tok = make_decoder(params, cfg, mem, batch)
    run(kc, vc, tok).block_until_ready()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); run(kc, vc, tok).block_until_ready(); ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts)) / cfg.tgt_len  # ms per generated token (for the whole batch)


def kv_stats(cfg, mem):
    """KV entries per layer at the end of generation, total MB (fp32), attention FLOPs while generating S."""
    S, d, L = cfg.tgt_len, cfg.d_model, cfg.n_layers
    entries = mem + S
    mb = 2 * L * entries * d * 4 / 1e6
    att_flops = sum(4 * (mem + t + 1) * d for t in range(S)) * L  # QK^T + AV per generated token
    return entries, mb, att_flops


def style(ax, title, xl=None, yl=None):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    if xl: ax.set_xlabel(xl, color=MUTED)
    if yl: ax.set_ylabel(yl, color=MUTED)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(FIG, exist_ok=True)
    cfg_b, p_base, meta_b = load("baseline")
    cfg_g, p_bott, meta_g = load("bottleneck")
    cfg = cfg_g
    budget = cfg.n_bottleneck + cfg.local_window
    data, _ = bt.build_corpus()
    wins = bt.sample_windows(data["test"], 1024, cfg.win, np.random.default_rng(99))

    rows, nll = [], {}
    for mem in [0, 16, budget, 64, 128, cfg.ctx_len]:
        nll[f"trunc_{mem}"] = eval_baseline(p_base, cfg_b, wins, mem)
    nll["bottleneck"] = eval_bottleneck(p_bott, cfg_g, wins)

    def summ(name, key, mem, model):
        x = nll[key] / LN2
        se = x.std(ddof=1) / math.sqrt(len(x))
        e, mb, fl = kv_stats(cfg, mem)
        return {"setting": name, "model": model, "context_slots": mem, "bpb": float(x.mean()),
                "bpb_ci95": [float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)],
                "perplexity": float(np.exp(nll[key].mean())), "kv_entries_per_layer": e,
                "kv_cache_mb_fp32": mb, "attention_mflops": fl / 1e6}

    rows.append(summ(f"Baseline, full context ({cfg.ctx_len} bytes)", f"trunc_{cfg.ctx_len}", cfg.ctx_len, "baseline"))
    rows.append(summ(f"Baseline, truncated to last {budget} bytes", f"trunc_{budget}", budget, "baseline"))
    rows.append(summ(f"Bottleneck ({cfg.n_bottleneck} learned tokens + last {cfg.local_window} bytes)",
                     "bottleneck", budget, "bottleneck"))
    curve = [{"context_slots": m, "bpb": float((nll[f"trunc_{m}"] / LN2).mean())}
             for m in [0, 16, budget, 64, 128, cfg.ctx_len]]

    # paired tests on per-window loss
    t_vs_trunc = stats.ttest_rel(nll["bottleneck"], nll[f"trunc_{budget}"])
    t_vs_full = stats.ttest_rel(nll["bottleneck"], nll[f"trunc_{cfg.ctx_len}"])
    w_vs_trunc = stats.wilcoxon(nll["bottleneck"], nll[f"trunc_{budget}"])
    win_rate = float((nll["bottleneck"] < nll[f"trunc_{budget}"]).mean())

    full, trunc, bott = rows
    gap_closed = (trunc["bpb"] - bott["bpb"]) / (trunc["bpb"] - full["bpb"]) if trunc["bpb"] != full["bpb"] else float("nan")

    # latency with KV-cache (same weights; cost is set by cache size)
    lat_full = time_decode(p_base, cfg_b, cfg.ctx_len)
    lat_bott = time_decode(p_base, cfg_b, budget)

    # projection for longer contexts (theoretical, same K, W, S)
    proj = []
    for P in [256, 1024, 4096, 16384]:
        full_e, bott_e = P + cfg.tgt_len, budget + cfg.tgt_len
        proj.append({"context_len": P, "kv_entries_full": full_e, "kv_entries_bottleneck": bott_e,
                     "kv_reduction_%": 100 * (1 - bott_e / full_e)})

    result = {
        "task": "byte-level next-token prediction on held-out Python standard-library files",
        "n_test_windows": len(wins), "context_len": cfg.ctx_len, "target_len": cfg.tgt_len,
        "n_bottleneck_tokens": cfg.n_bottleneck, "local_window": cfg.local_window,
        "params_baseline": meta_b["n_params"], "params_bottleneck": meta_g["n_params"],
        "train_steps": meta_b["steps"], "train_minutes": {"baseline": meta_b["train_minutes"],
                                                           "bottleneck": meta_g["train_minutes"]},
        "rows": rows, "truncation_curve": curve,
        "bottleneck_vs_truncated": {"bpb_reduction_%": 100 * (trunc["bpb"] - bott["bpb"]) / trunc["bpb"],
                                    "paired_t": float(t_vs_trunc.statistic), "p_ttest": float(t_vs_trunc.pvalue),
                                    "p_wilcoxon": float(w_vs_trunc.pvalue), "windows_better_%": 100 * win_rate},
        "bottleneck_vs_full": {"bpb_gap": bott["bpb"] - full["bpb"], "p_ttest": float(t_vs_full.pvalue),
                               "gap_closed_vs_truncation_%": 100 * gap_closed},
        "efficiency_vs_full": {"kv_reduction_%": 100 * (1 - bott["kv_entries_per_layer"] / full["kv_entries_per_layer"]),
                               "attention_flops_reduction_%": 100 * (1 - bott["attention_mflops"] / full["attention_mflops"]),
                               "decode_ms_per_token_full": lat_full, "decode_ms_per_token_bottleneck": lat_bott,
                               "decode_latency_reduction_%": 100 * (1 - lat_bott / lat_full),
                               "latency_note": "batch 8, CPU, median of 7 runs, same weights with different KV-cache size"},
        "long_context_projection": proj,
    }
    json.dump(result, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)

    # ---------------- figures ----------------
    fig, ax = plt.subplots(figsize=(6.8, 4))
    for kind, col, lab in [("baseline", BLUE, "Baseline Transformer"), ("bottleneck", GREEN, "Bottleneck-Token Transformer")]:
        r = list(csv.DictReader(open(os.path.join(OUT, f"train_log_{kind}.csv"))))
        ax.plot([int(x["step"]) for x in r], [float(x["val_loss"]) / LN2 for x in r], color=col, lw=2, label=lab, marker="o", ms=4)
    ax.legend(frameon=False); style(ax, "Validation loss during training", "Training step", "Bits per byte")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "training_curves.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4))
    ax.plot([c["context_slots"] for c in curve], [c["bpb"] for c in curve], color=ORANGE, lw=2, marker="o", ms=6,
            label="Baseline with truncated context")
    ax.scatter([budget], [bott["bpb"]], color=GREEN, s=110, zorder=5, edgecolor="white", linewidth=2,
               label=f"Bottleneck ({cfg.n_bottleneck} learned + {cfg.local_window} recent)")
    ax.annotate(f"{bott['bpb']:.3f}", (budget, bott["bpb"]), textcoords="offset points", xytext=(10, 6), color=INK)
    ax.annotate(f"{trunc['bpb']:.3f}", (budget, trunc["bpb"]), textcoords="offset points", xytext=(10, -14), color=MUTED)
    ax.annotate(f"full context {full['bpb']:.3f}", (cfg.ctx_len, full["bpb"]), textcoords="offset points",
                xytext=(-95, 10), color=MUTED)
    ax.legend(frameon=False); style(ax, "Quality vs context memory (lower is better)", "Context slots kept in memory", "Bits per byte")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "quality_vs_memory.png"), dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    labs = ["Full context", "Bottleneck"]
    for ax, vals, title, unit in [
        (axes[0], [full["kv_cache_mb_fp32"], bott["kv_cache_mb_fp32"]], "KV-cache memory per sequence", "MB (fp32)"),
        (axes[1], [lat_full, lat_bott], "Decode latency (batch 8, CPU)", "ms per generated token")]:
        ax.bar(labs, vals, color=[BLUE, GREEN], width=0.5, edgecolor="white", linewidth=2)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02, f"{v:.2f}", ha="center", color=INK)
        ax.set_ylim(0, max(vals) * 1.2); style(ax, title, yl=unit); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "efficiency.png"), dpi=160); plt.close(fig)

    # markdown summary
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("# Baseline vs Bottleneck-Token Transformer\n\n")
        f.write(f"{len(wins)} held-out windows · context {cfg.ctx_len} bytes → predict {cfg.tgt_len} bytes\n\n")
        f.write("| Setting | Context slots | BPB (95% CI) | Perplexity | KV entries/layer | KV MB | Attention MFLOPs |\n|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['setting']} | {r['context_slots']} | {r['bpb']:.3f} [{r['bpb_ci95'][0]:.3f}, {r['bpb_ci95'][1]:.3f}] | "
                    f"{r['perplexity']:.2f} | {r['kv_entries_per_layer']} | {r['kv_cache_mb_fp32']:.2f} | {r['attention_mflops']:.1f} |\n")
        f.write("\n```json\n" + json.dumps({k: result[k] for k in ["bottleneck_vs_truncated", "bottleneck_vs_full", "efficiency_vs_full"]}, indent=2) + "\n```\n")
    print(open(os.path.join(OUT, "summary.md")).read())


if __name__ == "__main__":
    main()
