"""Bottleneck-Token Transformer – the Smart Cascade's information bottleneck, built into attention.

The Smart Cascade (system level) replaces a long failed trajectory with a <=32-token hint
before the 7B model reads it. This module moves the same idea *inside* a Transformer:

* K learned **bottleneck tokens** G are inserted after the far part of the context and before
  its last W tokens:  [P_far] [G] [P_recent (W)] [S].
* G may attend to all of P_far, so it learns to summarise it.
* The recent window and the targets S may attend only to G, the recent window and earlier S
  tokens – never to P_far.
* At inference the KV-cache for P can therefore be thrown away after G is computed:
  memory per layer drops from |P| + |S| to K + W + |S| entries.

Two models are trained from scratch with identical data, size, optimiser and steps:

    baseline    – standard causal Transformer (full attention)
    bottleneck  – same network + K bottleneck-token embeddings + the bottleneck attention mask

Task: byte-level next-token prediction on Python source code (the CPython standard library
of the running interpreter, split by file into train / val / test).

Usage
-----
    python training/bottleneck_transformer.py --model baseline   --steps 1500
    python training/bottleneck_transformer.py --model bottleneck --steps 1500
    python training/evaluate_bottleneck.py
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import pickle
import sysconfig
import time
from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "bottleneck_transformer")


@dataclass
class Config:
    vocab: int = 256          # bytes
    n_bottleneck: int = 16    # K learned bottleneck tokens
    local_window: int = 16    # W most recent context tokens kept visible to S
    ctx_len: int = 256        # |P| long context (e.g. failed code / earlier file content)
    tgt_len: int = 128        # |S| tokens to predict after the context
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 4
    mlp_mult: int = 4
    batch: int = 16
    lr: float = 1e-3
    warmup: int = 200
    weight_decay: float = 0.1
    seed: int = 0

    @property
    def win(self) -> int:  # raw bytes per training window (+1 for the shifted target)
        return self.ctx_len + self.tgt_len + 1


# ---------------------------------------------------------------------------
# Data: Python source code, split by file
# ---------------------------------------------------------------------------
def build_corpus(corpus_dir: str | None = None, max_mb: float = 24.0):
    root = corpus_dir or sysconfig.get_paths()["stdlib"]
    files = sorted(f for f in glob.glob(os.path.join(root, "**", "*.py"), recursive=True)
                   if "site-packages" not in f and "dist-packages" not in f)
    splits = {"train": [], "val": [], "test": []}
    budget = {"train": max_mb * 0.9e6, "val": max_mb * 0.05e6, "test": max_mb * 0.05e6}
    used = {k: 0 for k in splits}
    for f in files:
        rel = os.path.relpath(f, root)
        h = int(hashlib.md5(rel.encode()).hexdigest(), 16) % 100
        part = "train" if h < 90 else ("val" if h < 95 else "test")
        if used[part] >= budget[part]:
            continue
        try:
            b = open(f, "rb").read()
        except OSError:
            continue
        if len(b) < 600:
            continue
        splits[part].append(np.frombuffer(b + b"\n\n", dtype=np.uint8))
        used[part] += len(b)
    return {k: np.concatenate(v) for k, v in splits.items()}, root


def sample_windows(arr: np.ndarray, n: int, win: int, rng: np.random.Generator) -> np.ndarray:
    idx = rng.integers(0, len(arr) - win, size=n)
    return np.stack([arr[i:i + win] for i in idx]).astype(np.int32)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def init_params(cfg: Config, key, with_bottleneck: bool):
    d, L = cfg.d_model, cfg.n_layers
    ks = jax.random.split(key, 4 + 4 * L)
    s = 0.02
    p = {"emb": jax.random.normal(ks[0], (cfg.vocab, d)) * s, "blocks": [],
         "ln_f": {"g": jnp.ones(d), "b": jnp.zeros(d)}}
    if with_bottleneck:
        p["bott"] = jax.random.normal(ks[1], (cfg.n_bottleneck, d)) * s
    for l in range(L):
        k1, k2, k3, k4 = ks[4 + 4 * l: 8 + 4 * l]
        p["blocks"].append({
            "ln1": {"g": jnp.ones(d), "b": jnp.zeros(d)},
            "wqkv": jax.random.normal(k1, (d, 3 * d)) * s,
            "wo": jax.random.normal(k2, (d, d)) * s / math.sqrt(2 * L),
            "ln2": {"g": jnp.ones(d), "b": jnp.zeros(d)},
            "w1": jax.random.normal(k3, (d, cfg.mlp_mult * d)) * s,
            "b1": jnp.zeros(cfg.mlp_mult * d),
            "w2": jax.random.normal(k4, (cfg.mlp_mult * d, d)) * s / math.sqrt(2 * L),
            "b2": jnp.zeros(d),
        })
    return p


def layer_norm(x, p, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + eps) * p["g"] + p["b"]


def rope(x, pos):
    """Rotary position embedding; x: (B, H, T, dh), pos: (T,)."""
    dh = x.shape[-1]
    inv = 1.0 / (10000 ** (jnp.arange(0, dh, 2) / dh))
    ang = pos[:, None] * inv[None, :]
    cos, sin = jnp.cos(ang), jnp.sin(ang)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return jnp.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).reshape(x.shape)


def forward(params, cfg: Config, x_emb, pos, mask):
    """x_emb: (B, T, d) input embeddings; mask: (T, T) bool, True = may attend."""
    B, T, d = x_emb.shape
    H, dh = cfg.n_heads, d // cfg.n_heads
    h = x_emb
    for blk in params["blocks"]:
        a = layer_norm(h, blk["ln1"]) @ blk["wqkv"]
        q, k, v = jnp.split(a, 3, -1)
        q, k, v = (t.reshape(B, T, H, dh).transpose(0, 2, 1, 3) for t in (q, k, v))
        q, k = rope(q, pos), rope(k, pos)
        att = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(dh)
        att = jnp.where(mask[None, None], att, -1e9)
        o = jax.nn.softmax(att, -1) @ v
        h = h + o.transpose(0, 2, 1, 3).reshape(B, T, d) @ blk["wo"]
        m = jax.nn.gelu(layer_norm(h, blk["ln2"]) @ blk["w1"] + blk["b1"]) @ blk["w2"] + blk["b2"]
        h = h + m
    return layer_norm(h, params["ln_f"]) @ params["emb"].T  # tied output head


# ---------------------------------------------------------------------------
# Sequence layouts + masks
# ---------------------------------------------------------------------------
def causal_mask(T):
    i = jnp.arange(T)
    return i[None, :] <= i[:, None]


def bottleneck_mask(cfg: Config, local_window: int | None = None):
    """Layout: [P_far (P-W)] [G (K)] [P_recent (W)] [S].

    The bottleneck tokens sit *before* the recent window, so recent bytes stay adjacent to the
    targets and relative positions (RoPE) are unchanged for local patterns.
    """
    W = cfg.local_window if local_window is None else local_window
    P, K, S = cfg.ctx_len, cfg.n_bottleneck, cfg.tgt_len
    F = P - W
    T = P + K + S
    i = jnp.arange(T)[:, None]
    j = jnp.arange(T)[None, :]
    causal = j <= i
    j_far, j_G, j_after = j < F, (j >= F) & (j < F + K), j >= F + K
    i_far, i_G, i_after = i < F, (i >= F) & (i < F + K), i >= F + K
    allow_far = i_far & j_far & causal
    allow_G = i_G & (j_far | j_G) & causal              # summary tokens read the far context
    allow_after = i_after & (j_G | (j_after & causal))  # recent bytes + targets never see the far context
    return allow_far | allow_G | allow_after


def baseline_inputs(params, cfg, win):
    """win: (B, ctx+tgt+1). Standard LM over the contiguous ctx+tgt bytes."""
    x = win[:, :-1]
    T = x.shape[1]
    return params["emb"][x], jnp.arange(T, dtype=jnp.float32), causal_mask(T)


def bottleneck_inputs(params, cfg, win, mask):
    P, F = cfg.ctx_len, cfg.ctx_len - cfg.local_window
    B = win.shape[0]
    g = jnp.broadcast_to(params["bott"][None], (B, cfg.n_bottleneck, cfg.d_model))
    x = jnp.concatenate([params["emb"][win[:, :F]], g, params["emb"][win[:, F:P + cfg.tgt_len]]], 1)
    return x, jnp.arange(x.shape[1], dtype=jnp.float32), mask


def xent(logits, targets, weights):
    lp = jax.nn.log_softmax(logits, -1)
    nll = -jnp.take_along_axis(lp, targets[..., None], -1)[..., 0]
    return (nll * weights).sum() / weights.sum()


def make_loss(cfg: Config, kind: str):
    P, K, S = cfg.ctx_len, cfg.n_bottleneck, cfg.tgt_len
    if kind == "baseline":
        def loss_fn(params, win):
            x, pos, m = baseline_inputs(params, cfg, win)
            logits = forward(params, cfg, x, pos, m)
            return xent(logits, win[:, 1:], jnp.ones(win[:, 1:].shape))
        return loss_fn

    mask = bottleneck_mask(cfg)
    F = P - cfg.local_window

    def loss_fn(params, win):
        x, pos, m = bottleneck_inputs(params, cfg, win, mask)
        logits = forward(params, cfg, x, pos, m)
        B = win.shape[0]
        # far positions 0..F-2 predict bytes 1..F-1; position F-1 is followed by a bottleneck token
        # (dropped); bottleneck slots have no target except the last, which predicts byte F; the
        # recent window and target positions predict the following bytes up to P+S.
        tgt = jnp.concatenate([win[:, 1:F], jnp.zeros((B, K - 1), jnp.int32), win[:, F:P + S + 1]], 1)
        w = jnp.concatenate([jnp.ones((B, F - 1)), jnp.zeros((B, K - 1)), jnp.ones((B, P + S - F + 1))], 1)
        logits = jnp.concatenate([logits[:, :F - 1], logits[:, F:]], 1)
        return xent(logits, tgt, w)
    return loss_fn


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(kind: str, steps: int, cfg: Config, eval_every: int = 250, corpus: str | None = None):
    os.makedirs(OUT, exist_ok=True)
    data, root = build_corpus(corpus)
    print(f"corpus: {root} | train {len(data['train'])/1e6:.1f} MB, "
          f"val {len(data['val'])/1e6:.2f} MB, test {len(data['test'])/1e6:.2f} MB")
    rng = np.random.default_rng(cfg.seed)
    val_win = sample_windows(data["val"], 256, cfg.win, np.random.default_rng(1234))

    params = init_params(cfg, jax.random.PRNGKey(cfg.seed), kind == "bottleneck")
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    sched = optax.warmup_cosine_decay_schedule(0.0, cfg.lr, cfg.warmup, steps, cfg.lr * 0.1)
    opt = optax.chain(optax.clip_by_global_norm(1.0),
                      optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=cfg.weight_decay))
    state = opt.init(params)
    loss_fn = make_loss(cfg, kind)

    @jax.jit
    def step(params, state, win):
        loss, g = jax.value_and_grad(loss_fn)(params, win)
        upd, state = opt.update(g, state, params)
        return optax.apply_updates(params, upd), state, loss

    eval_loss = jax.jit(loss_fn)
    log_path = os.path.join(OUT, f"train_log_{kind}.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "train_loss", "val_loss", "elapsed_s"])
    print(f"model={kind} params={n_params/1e6:.2f}M steps={steps}")
    t0, run = time.time(), []
    for s in range(1, steps + 1):
        win = jnp.asarray(sample_windows(data["train"], cfg.batch, cfg.win, rng))
        params, state, loss = step(params, state, win)
        run.append(float(loss))
        if s % eval_every == 0 or s == steps:
            vl = float(np.mean([eval_loss(params, jnp.asarray(val_win[i:i + 64]))
                                for i in range(0, len(val_win), 64)]))
            tl = float(np.mean(run[-eval_every:]))
            el = time.time() - t0
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([s, tl, vl, round(el, 1)])
            print(f"step {s:5d} | train {tl:.4f} | val {vl:.4f} | "
                  f"{el/60:.1f} min", flush=True)
    with open(os.path.join(OUT, f"params_{kind}.pkl"), "wb") as f:
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), f)
    with open(os.path.join(OUT, f"config_{kind}.json"), "w") as f:
        json.dump({**asdict(cfg), "model": kind, "steps": steps, "n_params": int(n_params),
                   "corpus": root, "train_minutes": round((time.time() - t0) / 60, 1),
                   "jax": jax.__version__, "device": str(jax.devices()[0])}, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["baseline", "bottleneck"], required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--corpus", default=None, help="folder of .py files (default: Python stdlib)")
    a = ap.parse_args()
    train(a.model, a.steps, Config(), corpus=a.corpus)
