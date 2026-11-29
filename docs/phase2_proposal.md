# Phase 2 – Bottleneck Selection and Proposed Modification

**Project: GreenGate** – *Every Token Counts – Test-Gated Transformer Cascades with KV-Lean Attention Bottlenecks for Carbon-Aware Code Generation*

## 1. Selection

| | |
|---|---|
| **Architecture** | Decoder-only Transformer |
| **Limitation** | Inference cost grows with context length: quadratic attention prefill, linear per-token decoding, linear KV-cache memory |
| **Proposed modification** | **Smart Cascade Transformer**: a two-tier, *conditionally computed* Transformer system with an execution-gated router and a 32-token **information bottleneck** between tiers, plus stage-wise token budgets |
| **Architecture-level version (trained)** | Bottleneck-Token Transformer: learned summary tokens + a bottleneck attention mask inside one network (§7) |
| **Extension (future work)** | Training-free KV-cache compression inside the expensive tier's attention layers (§8) |

## 2. The limitation, stated precisely

For a decoder with $L$ layers, width $d$ and a prompt of $n$ tokens, generating $m$ tokens costs about

$$\text{FLOPs}\approx \underbrace{L\,(c_1 n d^2 + c_2 n^2 d)}_{\text{prefill}} \;+\; \underbrace{L\sum_{j=1}^{m}\big(c_1 d^2 + c_2 (n+j) d\big)}_{\text{decode}}$$

The KV-cache stores $2Lnd$ values. Every prompt token is paid for three times: in prefill compute (part of it quadratically), in every later decoding step, and in memory. The bigger the model ($d$, $L$), the higher the price per token.

**Where this hurts most: agentic self-correction.** When a model's answer fails and is retried, the usual approach appends the failed attempt and its error to the prompt. The prompt grows with every failure, and in a two-model setup the growing prompt lands on the largest model:

$$n^{std}_{esc} = n_{task} + n_{code} + n_{tb}$$

We call this **trajectory bloat**. Errors that are trivial to explain (a missing colon, a typo'd variable name) arrive with long tracebacks and whole failed programs. In our HumanEval experiments, 44% of escalated failures were `SyntaxError` and 23% `NameError`.

## 3. The modification as an architecture

The Smart Cascade is not just "two models called one after the other." It is a single inference architecture with three structural components. Each one maps onto an established idea in Transformer design.

```
                 ┌──────────────────────────── Smart Cascade Transformer ─────────────────────────────┐
 input x ──►  [ Shallow path: 1.5B Transformer ] ──► ŷ₁ ──► [ Execution gate g(ŷ₁) ] ──pass──► output ŷ₁
                                                                    │ fail (error type e)
                                                                    ▼
                                              [ Bottleneck: 1.5B → z, |z| ≤ B(e) tokens ]
                                                                    │  x ⊕ z  (no ŷ₁, no traceback)
                                                                    ▼
                                              [ Deep path: 7B Transformer ] ──► ŷ₂ ──► gate ──► output ŷ₂
                 └────────────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Conditional computation (shallow path / deep path)

Mixture-of-Experts and early-exit Transformers save compute by running only part of the network for each input. The Smart Cascade applies the same principle at model granularity:

$$\hat y(x)=\begin{cases}f_{1.5B}(x) & \text{if } g(f_{1.5B}(x))=1\\ f_{7B}\big(x \oplus z(x)\big) & \text{otherwise}\end{cases}$$

The 1.5B model is the *early exit*; the 7B model is the *deep path*. In our experiments, 44.5% of inputs (73 of 164) exited early and never touched the 7B parameters.

### 3.2 Execution-gated router

MoE routers and early-exit heads are *learned*, so they can route wrongly with confidence. Here the gate is a deterministic verifier:

$$g(\hat y)=\mathbb 1\big[\text{all hidden tests pass on } \hat y\big]$$

The gate never sends a correct answer to the deep path, and it never lets a failing one exit. It also produces the error type $e$ for free, which the bottleneck uses (§3.3, §6).

### 3.3 Information bottleneck between the tiers

The key change is what crosses from the shallow path to the deep path. Instead of the raw trajectory $(\hat y_1, \text{traceback})$, the shallow model compresses it into a message $z$ of at most $B$ tokens:

$$z = \text{Compress}_{1.5B}(\hat y_1, e),\qquad |z|\le B=32$$

This acts like a bottleneck layer: it keeps the information the deep path needs (the root cause and the fix) and throws away the rest. The deep path's input length becomes

$$n^{smart}_{esc}=n_{task}+|z|\ \le\ n_{task}+32$$

### 3.4 What this does inside the 7B model's attention

Let $r = n^{smart}_{esc}/n^{std}_{esc}$. Inside the 7B model:

| Cost term | Scales with | Reduction factor |
|---|---|---|
| Attention scores in prefill ($QK^\top$, $AV$) | $n^2$ | $r^2$ |
| Projections and MLP in prefill | $n$ | $r$ |
| Attention per decoded token | $n+j$ | ≈ $r$ (early tokens) |
| KV-cache memory | $n$ | $r$ |

*Illustrative example* (typical HumanEval sizes): $n_{task}=150,\ n_{code}=100,\ n_{tb}=120$ gives $n^{std}=370$ and $n^{smart}=182$, so $r\approx0.49$. Attention-score FLOPs in prefill fall to $r^2\approx0.24$ of the standard cascade's (−76%), and KV-cache memory roughly halves.

So the modification acts directly on the Transformer's quadratic bottleneck: it shrinks $n$ *before* attention ever runs, on exactly the model where each token costs most.

## 4. Mathematical cost model – the B-Token economy

Each task's compute is weighted by model size (billions of parameters):

$$C_i = T_{c}(i)\,W_c + T_{e}(i)\,W_e,\qquad W_c=1.5,\ W_e=7.0$$

For an escalated task, the change from Standard to Smart is

$$\Delta C_i = \underbrace{W_c\,(n_{sum\_prompt}+|z|)}_{\text{added: bottleneck on shallow path}}\;-\;\underbrace{W_e\,\big[(n_{code}+n_{tb}-|z|)+\Delta m\big]}_{\text{removed: context + rambling on deep path}}$$

**Break-even condition.** The modification saves compute whenever

$$\frac{W_e}{W_c}\,\big[(n_{code}+n_{tb}-|z|)+\Delta m\big] \;>\; n_{sum\_prompt}+|z|$$

With $W_e/W_c\approx4.67$, every deep-path token removed pays for about 4.7 shallow-path tokens. The summary prompt is roughly $n_{code}$ plus a short error line, so the inequality holds whenever the removed context is larger than about a fifth of the summary prompt – true for almost every real failure.

**Across a dataset**, with escalation rate $p$: $\mathbb E[\Delta C]=p\cdot\mathbb E[\Delta C_i\mid\text{escalated}]$. Savings grow with how often the shallow path fails; HumanEval's $p\approx0.55$ makes it a good testbed.

## 5. Token budgets as a control mechanism

| Stage | Path | Output budget | Rationale |
|---|---|---|---|
| First attempt | Shallow (1.5B) | 128 | Forces a concise solution; cheap to retry |
| Bottleneck $z$ | Shallow (1.5B) | 32 | Enough for "root cause + fix" in one sentence |
| Correction | Deep (7B) | 384 | Room for a real fix |

A short, precise $z$ also cuts the deep path's **output**: with a diagnosis instead of a traceback, the 7B model explains less and writes the fix directly.

**Leakage control.** The gate sanitises errors before any model sees them: `AssertionError` becomes "a hidden test failed", other exceptions are reduced to type + generic description, and asserted expressions are masked in tracebacks.

## 6. Adaptive bottleneck width (implemented extension)

A fixed 32-token bottleneck can lose context on hard logic errors. Because the gate already returns the error type $e$, the bottleneck width can depend on it at no extra cost:

$$B(e)=\begin{cases}24 & e\in\{\text{SyntaxError, IndentationError, NameError, ImportError}\}\\ 32 & e\in\{\text{TypeError, IndexError, KeyError, ValueError, …}\}\\ 48 & e\in\{\text{AssertionError, TimeoutError, RecursionError}\}\end{cases}$$

Surface errors get a narrower channel; logic errors, where the diagnosis must describe behaviour, get a wider one. It is enabled with `--adaptive-summary` (benchmark) or the toggle in the app's advanced settings.

## 7. Architecture-level modification (implemented and trained): Bottleneck-Token Transformer

Sections 3–6 apply the bottleneck *between* two Transformers. This section builds the same idea *inside* a single Transformer and trains it, so the modification is a change to the network itself: new learned parameters and a new attention pattern.

### 7.1 Design

$K$ learned **bottleneck tokens** $G=(g_1,\dots,g_K)$, with trainable embeddings, are inserted after the far part of the context and before its last $W$ tokens:

$$[\,P_{far}\ (n-W)\,]\ [\,G\ (K)\,]\ [\,P_{recent}\ (W)\,]\ [\,S\,]$$

The attention mask $M_{ij}$ (1 = token $i$ may attend to token $j$) is

$$M_{ij}=\begin{cases}
\mathbb 1[j\le i] & i,j\in P_{far}\\
\mathbb 1[j\le i]\cdot\mathbb 1[j\in P_{far}\cup G] & i\in G\\
\mathbb 1[j\in G]\ \lor\ \big(\mathbb 1[j\le i]\cdot\mathbb 1[j\in P_{recent}\cup S]\big) & i\in P_{recent}\cup S\\
0 & \text{otherwise}
\end{cases}$$

The bottleneck tokens read the whole far context and are trained, through the ordinary language-modelling loss, to carry what later tokens need. Everything after them can only reach the far context *through* them. So once $G$ is computed, the far context's KV-cache can be thrown away:

$$\text{KV entries per layer:}\quad n+|S| \;\longrightarrow\; K+W+|S|$$

**Design note.** A first version placed $G$ between $P_{recent}$ and $S$. That moved the most recent bytes $K$ positions away from the targets in the rotary position encoding, so the model had to relearn local patterns, and it scored worse (1.964 vs 1.949 bits/byte). Placing $G$ *before* the recent window keeps local relative positions intact.

### 7.2 Training setup (Phase 3)

| | Baseline Transformer | Bottleneck-Token Transformer |
|---|---|---|
| Layers / width / heads | 4 / 192 / 4, RoPE, pre-LayerNorm | same |
| Parameters | 1,825,920 | 1,828,992 (+3,072 for $K=16$ embeddings) |
| Attention | causal | bottleneck mask above |
| Data | byte-level Python source (CPython standard library), split by file | same |
| Optimiser / steps | AdamW, warm-up + cosine, 1,500 steps × 16 windows | same |
| Context → target | 256 bytes → 128 bytes | same, with $K=16$, $W=16$ |

Results are reported in the Phase 3 report, §3.

## 8. Future work – attention-level extension: KV-cache compression in the deep path

The bottleneck shrinks the deep path's input. A second, complementary change can shrink what the deep path *keeps in attention* while it decodes, without retraining.

**Method.** Training-free KV-cache eviction keeps only a budget of $k$ key/value entries per layer and head:

- **Attention sinks** (StreamingLLM): always keep the first few tokens, which absorb a large share of attention mass.
- **Heavy hitters** (H2O): keep the tokens with the largest accumulated attention scores.
- **Observation-window selection** (SnapKV): pick the entries that the end of the prompt (here, the task's docstring and the bottleneck message $z$) attends to most.

**Effect on the cost model.** Per-token decode attention drops from $O((n+j)\,d)$ to $O(k\,d)$, and KV memory from $2L(n+j)d$ to $2Lkd$:

$$\text{decode-attention saving} \approx 1-\frac{k}{\bar n},\qquad \bar n=n^{smart}_{esc}+\tfrac{m}{2}$$

**Why the two changes stack.** The bottleneck removes tokens that are *irrelevant by construction* (the failed code and traceback). KV eviction then removes tokens that turn out to be *irrelevant during decoding*. Together they attack the Transformer's context-length bottleneck at both the input level and the attention level.

**Expected impact and honest caveat.** HumanEval prompts after compression are short (about 150–250 tokens), so KV eviction would add only a modest saving here. Its value grows with context length, so the natural testbed is long-context agent benchmarks such as SWE-bench, where repository context and multi-turn trajectories reach thousands of tokens.

**Proposed experiment.** Run the Smart Cascade with SnapKV-style eviction at $k\in\{64,128,256\}$ on the 7B deep path; report Pass@1, decode latency, peak GPU memory and B-Tokens against the plain Smart Cascade, with a McNemar test for accuracy non-inferiority.

## 9. Hypotheses tested in Phase 3

| # | Hypothesis | Metric | Test |
|---|---|---|---|
| H1 | Smart Cascade lowers compute | Mean B-Tokens per task | Paired t-test + Wilcoxon |
| H2 | Less context reaches the 7B model | Escalation input tokens | Paired t-test on escalated tasks |
| H3 | Accuracy is not reduced | Pass@1 + 95% CI | t-interval overlap + exact McNemar |
| H4 | Both cascades beat the 7B model alone | Pass@1, cost per solved task | McNemar, ratio |
| H5 | No meaningful latency overhead | Wall-clock latency per task | Paired t-test |
| H6 | The trained Bottleneck-Token Transformer cuts KV memory and decode latency at a small quality cost | Bits per byte, KV-cache MB, ms per token | Paired t-test on held-out windows |

## 10. Risks

- The 1.5B bottleneck could misdiagnose the error. The deep path still sees the full task, and recovery was no worse in our experiments (25 vs 24 tasks).
- Savings depend on the escalation rate. If the shallow path rarely fails, there is little to save – but the system is then already cheap.
- B-Tokens are a size-weighted proxy for compute; wall-clock latency is reported alongside.

## References

1. A. Vaswani et al., "Attention Is All You Need," *NeurIPS*, 2017.
2. N. Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer," *ICLR*, 2017.
3. T. Schuster et al., "Confident Adaptive Language Modeling," *NeurIPS*, 2022.
4. Z. Zhang et al., "H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models," *NeurIPS*, 2023.
5. G. Xiao et al., "Efficient Streaming Language Models with Attention Sinks," *ICLR*, 2024.
6. Y. Li et al., "SnapKV: LLM Knows What You Are Looking for Before Generation," *NeurIPS*, 2024.
7. J. Mu, X. L. Li, N. Goodman, "Learning to Compress Prompts with Gist Tokens," *NeurIPS*, 2023.
8. J. Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding," *Neurocomputing*, 2024.
9. N. Ashok, J. George, M. Singh, "An Efficient LLM Agent Framework for Cost Optimization through Token Optimization and Trajectory Reduction," IEEE, 2026.
