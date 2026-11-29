# Phase 4 – Real-World Deployment: GreenGate Copilot

**Goal.** Wrap the improved model in a Streamlit interface for a practical domain.

**Domain.** Carbon-aware code generation for software engineering teams and programming labs.

**Live app:** <https://green-gate-gwvwadcvvm6l3hsr7aihcu.streamlit.app/>

## Features

- **Try It: Live Coding Assistant** – pick a task or write your own; see the verified code, the cascade trace (first attempt → hint → fix), per-task token and B-Token savings, and the prompts the 7B model receives under the Standard Cascade vs GreenGate.
- **Team Impact & Carbon Savings** – headline HumanEval results, an annual energy / CO₂ calculator, and benchmark charts.
- **Sidebar control plane** – token budgets, bottleneck width, adaptive budgeting, sandbox timeout and cost weights.

## Deliverables

| Item | Location |
|---|---|
| Demo guide | [`docs/phase4_demo_guide.md`](../../docs/phase4_demo_guide.md) |
| Streamlit app | [`app/streamlit_app.py`](../../app/streamlit_app.py) |
| Built-in tasks | [`src/smart_cascade/demo_tasks.py`](../../src/smart_cascade/demo_tasks.py) |
| Streamlit theme | [`.streamlit/config.toml`](../../.streamlit/config.toml) |
| Screenshots | [`docs/img/`](../../docs/img/) |

![Solve and verify](../../docs/img/demo_solve.png)

## Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

**Previous:** [Phase 3](../phase3_benchmark/README.md)
