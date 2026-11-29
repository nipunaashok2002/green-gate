import os
import sys

import pytest

jax = pytest.importorskip("jax")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
import numpy as np  # noqa: E402

import bottleneck_transformer as bt  # noqa: E402


def test_bottleneck_mask_hides_old_context():
    cfg = bt.Config()
    m = np.asarray(bt.bottleneck_mask(cfg))
    P, K, S, W = cfg.ctx_len, cfg.n_bottleneck, cfg.tgt_len, cfg.local_window
    F = P - W
    s_row = P + K + 3                            # a target token
    assert not m[s_row, :F].any()               # never sees the far context
    assert m[s_row, F:F + K].all()              # sees every bottleneck token
    assert m[s_row, F + K:F + K + W].all()      # sees the recent window
    assert not m[s_row, s_row + 1:].any()       # causal
    g_row = F + 2                                # a bottleneck token
    assert m[g_row, :F].all() and not m[g_row, g_row + 1:].any()


def test_forward_shapes():
    cfg = bt.Config(d_model=32, n_layers=1, n_heads=2, ctx_len=16, tgt_len=8, n_bottleneck=4, local_window=4)
    p = bt.init_params(cfg, jax.random.PRNGKey(0), True)
    win = np.random.default_rng(0).integers(0, 256, (2, cfg.win)).astype(np.int32)
    loss = bt.make_loss(cfg, "bottleneck")(p, win)
    assert np.isfinite(float(loss))
    loss_b = bt.make_loss(cfg, "baseline")(bt.init_params(cfg, jax.random.PRNGKey(0), False), win)
    assert np.isfinite(float(loss_b))
