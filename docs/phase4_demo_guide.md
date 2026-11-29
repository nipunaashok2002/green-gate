# Phase 4 – Real-World Deployment: GreenGate Copilot

**Project: GreenGate** – *Every Token Counts – Test-Gated Transformer Cascades with KV-Lean Attention Bottlenecks for Carbon-Aware Code Generation*

---

## 1. Domain and Practical Engineering Purpose

**Domain: Sustainable Cloud Software & Data Engineering Teams.**

**GreenGate Copilot** is a practical, user-focused AI coding platform designed for high-throughput engineering teams, software startups, and institutional programming laboratories. 

### What problem does it solve for users?
Most coding tasks in daily workflows are standard functions (e.g., parsing a timestamp, formatting a payload, calculating an average) and do not need a massive, energy-draining 7B–70B parameter model. Defaulting to giant models for every line of code burns unnecessary cloud computing budget and emits significant $\text{CO}_2$. 

Moreover, when standard AI tools make a small syntax or logic mistake, their retry loops resend hundreds of lines of broken code and verbose interpreter error tracebacks, causing explosive **Trajectory Bloat**.

### How GreenGate works from a user perspective (in 4 plain-English steps):
1. **⚡ Fast AI tries first:** A lightweight 1.5B edge model writes the code in milliseconds, using **~80% less energy** than a giant model.
2. **🧪 Automated tests check it:** The code is run against hidden unit tests in a secure, isolated sandbox. If it passes, the user gets their verified code immediately—saving 100% of the heavy model's energy!
3. **💡 1-Line hint if it fails:** If tests fail, rather than resending messy broken code, GreenGate compresses the mistake into a concise single-sentence note (e.g., *"Off-by-one: range should be len(xs) - k + 1"*).
4. **🎯 Heavy AI fixes it:** The 7B model reads only the original question and the short note, fixing the bug in one shot with zero wasted tokens.

---

## 2. Platform Architecture: Rich Control Plane & Two Intuitive Consoles

GreenGate Studio features an advanced **Inference Governor Control Plane** in the sidebar, alongside two specialized observability consoles:

```
┌────────────────────────────────────── GreenGate Copilot ─────────────────────────────────────┐
│  [ SIDEBAR CONTROL PLANE ]                  [ PRIMARY APPLICATION CONSOLES ]                 │
│  • Tier-1 (1.5B) Sampling Governors         [ ⚡ Try It: Live Coding Assistant ]             │
│    - Token Budget, Temp, Top-p, Rep Penalty   - Ready out-of-the-box (zero GPU needed)       │
│  • Information Bottleneck & Router            - Real-world data & backend coding tasks       │
│    - Limit B, Adaptive Budget, Gate Policy    - Step-by-step "Behind the Scenes" trace       │
│  • Tier-2 (7B) Reasoning Governors            - "See the Difference" prompt diff inspector   │
│    - Recovery Budget, Temp, Context Pruning                                                  │
│  • Sandbox Safety & Resource Limits         [ 🌍 Team Impact & Carbon Savings ]              │
│    - Hard Timeout, Mem Limit, Isolation       - High-level empirical benchmark KPIs          │
│  • Carbon Model & Compute Economy             - Interactive Team Carbon ROI Calculator       │
│    - Weights W_c & W_e, Grid CO₂ Factor       - Real-time annual kWh & CO₂ savings           │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Advanced Sidebar Control Plane
1. **⚡ Tier-1 Fast Model (1.5B Edge):**
   * *Max Output Tokens ($T_1$)* ($32–512$)
   * *Sampling Temperature ($T_1$)* ($0.0–1.0$, greedy decoding at $0.0$)
   * *Top-p Nucleus Sampling* ($0.1–1.0$, filtering cumulative probability mass)
   * *Repetition Penalty* ($1.0–1.5$, suppressing cyclic degenerate loops)
2. **🧬 Information Bottleneck & Router (Core Innovation):**
   * *Bottleneck Token Limit ($B$)* ($8–128$, bounding diagnostic hints)
   * *Adaptive Error-Conditioned Budgeting* (scaling tokens based on error severity)
   * *Routing Decision Policy* (Deterministic Sandbox Gate vs Conservative Lint vs Always-Escalate)
   * *Strict AST Error Sanitization* (stripping assertion ground truth to prevent test leakage)
3. **🛡️ Tier-2 Deep Reasoner (7B Heavy):**
   * *Max Recovery Tokens ($T_2$)* ($64–1024$)
   * *Reasoning Temperature ($T_2$)* ($0.0–1.0$)
   * *Attention Context Pruning* (Dynamic Information Bottleneck vs Sliding Window vs Full Trajectory)
4. **🔒 Sandbox Safety & Execution Limits:**
   * *Execution Hard Timeout* ($1–10\text{ s}$, killing infinite loops)
   * *Process Memory Ceiling* ($128\text{ MB}$, $256\text{ MB}$, $512\text{ MB}$)
   * *Isolation Protocol* (`python -I -B` subprocess vs AST pre-parsing vs Container emulation)
5. **🌱 Carbon Model & Compute Economy (Ashok et al., IEEE 2026):**
   * *Model Weights* ($W_c = 1.5, W_e = 7.0$)
   * *Grid Carbon Intensity* ($0.1–1.5\text{ kg CO}_2/\text{kWh}$, default $0.727$ India CEA baseline)

---

## 3. Practical Coding Workloads

* 📊 **Data Pipeline:** Time-series moving average smoothing (real-time stream filtering).
* 🛡️ **Web Security:** Clean palindrome token validator for auth middleware.
* 🔍 **Search Engine:** Word frequency lexical indexer.
* ⚡ **Analytics:** Second-largest distinct value filter (outlier removal).
* 📈 **IoT Telemetry:** Continuous peak sensor value tracker.
* ✏️ **Custom Code Lab:** Interactive function and test suite editor.

---

## 4. Launching the App

```bash
cd smart-cascade-genai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Launch GreenGate Copilot
streamlit run app/streamlit_app.py
```
Open your browser at `http://localhost:8501`.

---

## 5. Screenshots

**Landing view** – hero banner, 4-step explainer, task selector and sidebar control plane.

![Landing view](img/demo_dashboard.png)

**How it works** – the four steps of the Smart Cascade.

![How it works](img/demo_how.png)

**Sidebar control plane** – Tier-1, bottleneck and router settings.

![Sidebar](img/demo_sidebar.png)

**Solve & verify** – verified code, per-task savings and the cascade trace.

![Solve and verify](img/demo_solve.png)

**Behind the scenes** – first attempt, diagnostic hint, 7B fix.

![Trace](img/demo_trace.png)

**Prompt diff** – what the 7B model receives in the Standard Cascade vs GreenGate.

![Prompt diff](img/demo_prompt_diff.png)

**Team impact** – headline results and the annual carbon calculator.

![Team impact](img/demo_impact.png)

**Benchmark comparison** – Pass@1 and compute per solved problem on 164 HumanEval tasks.

![Benchmark](img/demo_benchmark.png)
