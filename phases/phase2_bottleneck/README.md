# Phase 2 – Bottleneck Selection and Proposed Modification

**Goal.** Select one limitation of the chosen architecture and propose a mathematical or structural modification that addresses it.

**Limitation.** Transformer inference cost grows with context length. In self-correcting code agents the failed code and traceback are appended to the prompt of the largest model (*trajectory bloat*): $n_{esc} = n_{task} + n_{code} + n_{tb}$.

**Modification, at two levels.**

- **System level – Smart Cascade.** A 1.5B model answers first; an execution gate (hidden tests) decides; on failure the 1.5B model writes a diagnosis of at most $B = 32$ tokens, and the 7B model receives only task + diagnosis, so $n_{esc} \le n_{task} + 32$. Framed as conditional computation with an execution-gated router and an information bottleneck; adaptive width $B(e)$ by error type.
- **Architecture level – Bottleneck-Token Transformer.** $K = 16$ learned summary tokens and an attention mask, so later tokens reach the far context only through the summaries and its KV-cache can be dropped.

## Deliverables

| Item | Location |
|---|---|
| Proposal (maths, cost model, hypotheses) | [`docs/phase2_proposal.md`](../../docs/phase2_proposal.md) |
| Cascade policies (Baseline, Standard, Smart) | [`src/smart_cascade/policies.py`](../../src/smart_cascade/policies.py) |
| Token budgets, cost weights, adaptive $B(e)$ | [`src/smart_cascade/config.py`](../../src/smart_cascade/config.py) |
| Execution gate and error sanitisation | [`src/smart_cascade/sandbox.py`](../../src/smart_cascade/sandbox.py) |
| Prompt templates (standard vs bottleneck) | [`src/smart_cascade/prompts.py`](../../src/smart_cascade/prompts.py) |
| Bottleneck attention mask and model | [`training/bottleneck_transformer.py`](../../training/bottleneck_transformer.py) |
| Mask unit test | [`tests/test_bottleneck_mask.py`](../../tests/test_bottleneck_mask.py) |

**Previous:** [Phase 1](../phase1_comparative_study/README.md) · **Next:** [Phase 3 – Benchmark](../phase3_benchmark/README.md)
