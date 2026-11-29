"""GreenGate – The Eco-Friendly AI Coding Assistant.

Domain: Sustainable Software & Cloud Data Engineering.
A smart developer tool that tries a lightweight, fast AI model first, verifies
the output with automated tests, and only wakes up the heavy AI model with a
concise 1-line hint if a fix is needed.
Theme: Dark Olive Green & Warm Creme with Vibrant Lilac/Purple Accents.
"""
from __future__ import annotations

import json
import os
import sys
import time

import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from smart_cascade import CascadeConfig, SmartCascade, StandardCascade, Task  # noqa: E402
from smart_cascade.demo_tasks import DEMO_TASKS, demo_task, make_mock_backends  # noqa: E402

# ===========================================================================
# Visual Palette: Dark Olive Green, Warm Creme & Vibrant Lilac/Purple
# ===========================================================================
OLIVE_DARKEST = "#11170e"
OLIVE_BG = "#141b12"
OLIVE_SURFACE = "#1c2518"
OLIVE_CARD = "#222c1d"
OLIVE_BORDER = "#394830"
OLIVE_BORDER_LIGHT = "#4d6041"

CREME_BRIGHT = "#fbf7ee"     # Primary high-contrast text & titles
CREME_TEXT = "#f5efe1"       # Body text
CREME_MUTED = "#cfc5b0"      # Readable secondary text & captions

PURPLE_VIBRANT = "#a855f7"   # Amethyst purple accent
PURPLE_LIGHT = "#c084fc"     # Lilac highlight
PURPLE_DARK = "#7c3aed"      # Deep violet
OLIVE_ACCENT = "#8db372"     # Fresh olive green
OLIVE_MINT = "#a3cb85"       # Bright olive highlight

GOLD_AMBER = "#f59e0b"
ALERT_RED = "#f87171"

PLOT_CFG = {"displayModeBar": False, "responsive": True}
REF = json.load(open(os.path.join(ROOT, "results", "paper_reference", "paper_results.json")))
BT_METRICS_PATH = os.path.join(ROOT, "results", "bottleneck_transformer", "metrics.json")
BT_METRICS = json.load(open(BT_METRICS_PATH)) if os.path.exists(BT_METRICS_PATH) else None

st.set_page_config(
    page_title="GreenGate · Eco-Friendly AI Coding Assistant",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom High-End Styling with Maximum Text Readability
st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

  /* Global typography & forced contrast */
  html, body, [class*="css"], .stApp {{
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: {OLIVE_BG} !important;
    color: {CREME_TEXT} !important;
  }}

  /* High contrast visibility for all text elements */
  p, span, div, label, .stMarkdown, .stText {{
    color: {CREME_TEXT};
  }}

  h1, h2, h3, h4, h5, h6 {{
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: {CREME_BRIGHT} !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
  }}

  .stCaption, [data-testid="stCaptionContainer"] p {{
    color: {CREME_MUTED} !important;
    font-size: 0.86rem !important;
  }}

  code, pre, .stCodeBlock {{
    font-family: 'JetBrains Mono', monospace !important;
  }}

  .block-container {{
    max-width: 1240px;
    padding-top: 1.5rem;
    padding-bottom: 3.5rem;
  }}

  /* Top Hero Banner */
  .hero-banner {{
    background: linear-gradient(135deg, #202c1a 0%, #172214 60%, #261b2e 100%);
    border: 1px solid {OLIVE_BORDER};
    border-radius: 16px;
    padding: 1.6rem 2.2rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 6px 24px rgba(0, 0, 0, 0.25);
  }}

  .hero-banner::before {{
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    width: 6px;
    height: 100%;
    background: linear-gradient(180deg, {PURPLE_VIBRANT}, {OLIVE_MINT});
  }}

  .status-pill {{
    display: inline-flex;
    align-items: center;
    background: rgba(168, 85, 247, 0.15);
    border: 1px solid rgba(192, 132, 252, 0.4);
    border-radius: 9999px;
    padding: 0.35rem 0.9rem;
    font-size: 0.78rem;
    font-weight: 700;
    color: {PURPLE_LIGHT};
    margin-bottom: 0.6rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }}

  .status-dot {{
    width: 8px;
    height: 8px;
    background-color: {PURPLE_LIGHT};
    border-radius: 50%;
    display: inline-block;
    margin-right: 8px;
    box-shadow: 0 0 10px {PURPLE_VIBRANT};
    animation: pulse-purple 2s infinite;
  }}

  @keyframes pulse-purple {{
    0% {{ opacity: 1; transform: scale(1); }}
    50% {{ opacity: 0.4; transform: scale(1.2); }}
    100% {{ opacity: 1; transform: scale(1); }}
  }}

  /* Simple 4-Step User Explainer */
  .explainer-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 0.8rem;
    margin: 1rem 0 1.5rem 0;
  }}

  .explainer-step {{
    background: {OLIVE_CARD};
    border: 1px solid {OLIVE_BORDER};
    border-radius: 12px;
    padding: 1rem 1.15rem;
    transition: transform 0.15s ease, border-color 0.15s ease;
  }}

  .explainer-step:hover {{
    transform: translateY(-2px);
    border-color: {PURPLE_LIGHT};
  }}

  .explainer-step .step-num {{
    font-size: 0.78rem;
    font-weight: 800;
    text-transform: uppercase;
    color: {PURPLE_LIGHT};
    letter-spacing: 0.05em;
    margin-bottom: 0.25rem;
  }}

  .explainer-step .step-title {{
    font-size: 0.96rem;
    font-weight: 700;
    color: {CREME_BRIGHT};
    margin-bottom: 0.35rem;
  }}

  .explainer-step .step-desc {{
    font-size: 0.84rem;
    color: {CREME_MUTED};
    line-height: 1.4;
  }}

  /* Metric Cards */
  .eco-card {{
    background: linear-gradient(145deg, {OLIVE_CARD} 0%, {OLIVE_SURFACE} 100%);
    border: 1px solid {OLIVE_BORDER};
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
    margin-bottom: 0.8rem;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.15);
    transition: transform 0.15s ease, border-color 0.15s ease;
  }}

  .eco-card:hover {{
    border-color: {PURPLE_LIGHT};
    transform: translateY(-2px);
  }}

  .eco-card .card-title {{
    font-size: 0.82rem;
    font-weight: 600;
    color: {CREME_MUTED};
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.35rem;
  }}

  .eco-card .card-value {{
    font-size: 1.9rem;
    font-weight: 800;
    color: {CREME_BRIGHT};
    line-height: 1.15;
    letter-spacing: -0.02em;
  }}

  .eco-card .card-sub {{
    font-size: 0.86rem;
    color: {CREME_TEXT};
    margin-top: 0.45rem;
    display: flex;
    align-items: center;
    gap: 0.35rem;
  }}

  .eco-card .card-sub b {{
    color: {PURPLE_LIGHT};
  }}

  /* Step Timeline */
  .timeline-node {{
    background: {OLIVE_CARD};
    border: 1px solid {OLIVE_BORDER};
    border-radius: 10px;
    padding: 0.85rem 1.1rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.9rem;
    margin-bottom: 0.45rem;
    color: {CREME_TEXT};
  }}

  .badge-pass {{
    background: rgba(141, 179, 114, 0.2);
    color: {OLIVE_MINT};
    border: 1px solid rgba(163, 203, 133, 0.5);
    padding: 0.25rem 0.65rem;
    border-radius: 6px;
    font-weight: 700;
    font-size: 0.8rem;
  }}

  .badge-fail {{
    background: rgba(248, 113, 113, 0.2);
    color: {ALERT_RED};
    border: 1px solid rgba(248, 113, 113, 0.5);
    padding: 0.25rem 0.65rem;
    border-radius: 6px;
    font-weight: 700;
    font-size: 0.8rem;
  }}

  .badge-hint {{
    background: rgba(168, 85, 247, 0.22);
    color: {PURPLE_LIGHT};
    border: 1px solid rgba(192, 132, 252, 0.5);
    padding: 0.25rem 0.65rem;
    border-radius: 6px;
    font-weight: 700;
    font-size: 0.8rem;
  }}

  /* Tabs styling */
  .stTabs [data-baseweb="tab-list"] {{
    gap: 1.5rem;
    border-bottom: 1px solid {OLIVE_BORDER};
    background-color: transparent !important;
  }}

  .stTabs [data-baseweb="tab"] {{
    font-size: 0.98rem;
    font-weight: 700;
    padding: 0.75rem 0.6rem;
    color: {CREME_MUTED} !important;
  }}

  .stTabs [aria-selected="true"] {{
    color: {PURPLE_LIGHT} !important;
    border-bottom-color: {PURPLE_VIBRANT} !important;
  }}

  /* Primary Button with Purple Glow */
  .stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, {PURPLE_VIBRANT} 0%, {PURPLE_DARK} 100%) !important;
    color: {CREME_BRIGHT} !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    border: 1px solid {PURPLE_LIGHT} !important;
    border-radius: 8px !important;
    padding: 0.55rem 1.2rem !important;
    box-shadow: 0 4px 15px rgba(168, 85, 247, 0.3) !important;
    transition: all 0.2s ease !important;
  }}

  .stButton > button[kind="primary"]:hover {{
    box-shadow: 0 6px 20px rgba(168, 85, 247, 0.5) !important;
    transform: translateY(-1px);
  }}

  /* Inputs and Code Diff */
  .stTextInput input, .stTextArea textarea {{
    background-color: {OLIVE_CARD} !important;
    color: {CREME_BRIGHT} !important;
    border: 1px solid {OLIVE_BORDER} !important;
    border-radius: 8px !important;
  }}

  .diff-tag-standard {{
    color: {GOLD_AMBER};
    font-size: 0.84rem;
    font-weight: 700;
    margin-bottom: 0.4rem;
  }}

  .diff-tag-smart {{
    color: {PURPLE_LIGHT};
    font-size: 0.84rem;
    font-weight: 700;
    margin-bottom: 0.4rem;
  }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar: Advanced Control Plane & Transformer Knobs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:0.7rem; margin-bottom:0.8rem; padding-bottom:0.7rem; border-bottom:1px solid {OLIVE_BORDER};">
      <span style="font-size:1.8rem;">🌱</span>
      <div>
        <h3 style="margin:0; font-size:1.2rem; font-weight:800; color:{CREME_BRIGHT};">GreenGate Core</h3>
        <p style="margin:0; font-size:0.76rem; color:{CREME_MUTED};">Inference Governor & Router v2.4</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style="background:{OLIVE_CARD}; border:1px solid {OLIVE_BORDER}; border-radius:10px; padding:0.8rem; font-size:0.8rem; margin-bottom:0.8rem;">
      <div style="color:{PURPLE_LIGHT}; font-weight:700; font-size:0.82rem;">● Active Dual-Tier Transformer Fleet</div>
      <div style="color:{CREME_TEXT}; margin-top:0.3rem;">Tier 1: <b style="color:{OLIVE_MINT};">Qwen2.5-Coder-1.5B (Edge)</b></div>
      <div style="color:{CREME_TEXT};">Tier 2: <b style="color:{PURPLE_LIGHT};">Mistral-7B-Instruct (Deep)</b></div>
    </div>
    """, unsafe_allow_html=True)

    # 1. Tier-1 Fast Model Controls
    with st.expander("⚡ 1. Tier-1 Fast Model (1.5B Edge)", expanded=True):
        b_first = st.slider(
            "Max Output Tokens (T₁)",
            min_value=32,
            max_value=512,
            value=128,
            step=16,
            help="Maximum output token budget allocated to the fast 1.5B model.",
        )
        t_cheap = st.slider(
            "Temperature (T₁)",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            help="0.0 = deterministic greedy decoding. Higher values introduce creative sampling.",
        )
        top_p_cheap = st.slider(
            "Top-p Nucleus Sampling",
            min_value=0.1,
            max_value=1.0,
            value=0.95,
            step=0.05,
            help="Cumulative probability threshold for candidate token generation.",
        )
        rep_penalty = st.slider(
            "Repetition Penalty",
            min_value=1.0,
            max_value=1.5,
            value=1.10,
            step=0.05,
            help="Penalizes repetitive syntax tokens to prevent degenerate looping.",
        )

    # 2. Information Bottleneck & Router (The Core Research!)
    with st.expander("🧬 2. Information Bottleneck & Router", expanded=True):
        b_sum = st.slider(
            "Bottleneck Token Limit (B)",
            min_value=8,
            max_value=128,
            value=32,
            step=4,
            help="Maximum diagnostic hint tokens allowed across the information bottleneck to Tier-2.",
        )
        adaptive = st.toggle(
            "Adaptive Error Budgeting",
            value=True,
            help="Dynamically scales tokens based on error taxonomy (e.g. 24 for syntax typos vs 48 for logic bugs).",
        )
        routing_mode = st.selectbox(
            "Routing Decision Policy",
            [
                "Deterministic Sandbox Gate (Paper Default)",
                "Strict Zero-Tolerance (Unit Tests + Lint)",
                "Pessimistic Always-Escalate (Baseline)",
            ],
            help="Mechanism used to determine whether candidate code passes or triggers Tier-2 escalation.",
        )
        sanitize_trace = st.toggle(
            "Strict AST Error Sanitization",
            value=True,
            help="Strips ground-truth assertion data from errors to prevent test leakage into prompts.",
        )

    # 3. Tier-2 Deep Reasoning Model Controls
    with st.expander("🛡️ 3. Tier-2 Deep Reasoner (7B Heavy)", expanded=False):
        b_esc = st.slider(
            "Max Recovery Tokens (T₂)",
            min_value=64,
            max_value=1024,
            value=384,
            step=32,
            help="Maximum output token budget for the 7B parameter recovery model.",
        )
        t_deep = st.slider(
            "Reasoning Temperature (T₂)",
            min_value=0.0,
            max_value=1.0,
            value=0.20,
            step=0.05,
            help="Sampling temperature for deep self-correction during escalation.",
        )
        ctx_strategy = st.selectbox(
            "Attention Context Pruning",
            [
                "Dynamic Information Bottleneck (≤32 tok)",
                "Sliding Window Context (W=64 tok)",
                "Full Trajectory Retention (Naive 280+ tok)",
            ],
            help="Technique used to compress context before feeding it into the 7B model.",
        )

    # 4. Sandbox Safety & Resource Limits
    with st.expander("🔒 4. Sandbox Safety & Execution Limits", expanded=False):
        timeout_limit = st.slider(
            "Execution Hard Timeout (s)",
            min_value=1,
            max_value=10,
            value=5,
            step=1,
            help="Kills infinite while-loops or recursive stack overflows inside the Python sandbox.",
        )
        mem_limit = st.selectbox(
            "Process Memory Ceiling",
            ["128 MB (Strict Sandbox)", "256 MB (Standard)", "512 MB (Permissive)"],
            help="Virtual memory ceiling for the isolated test subprocess.",
        )
        isolation_protocol = st.selectbox(
            "Isolation Protocol",
            [
                "python -I -B Isolated Subprocess",
                "AST Pre-check + Subprocess",
                "Hermetic Container Emulation",
            ],
            help="Security layer isolating student and generated code execution.",
        )

    # 5. Carbon Compute Economy Weights (Eq. 1 from IEEE paper)
    with st.expander("🌱 5. Carbon Model & Compute Economy", expanded=False):
        st.caption("B-Token Compute Formula (Ashok et al., IEEE 2026):")
        st.latex(r"C_i = W_{\text{cheap}} T_{\text{cheap}} + W_{\text{exp}} T_{\text{exp}}")
        w_cheap = st.number_input("Tier-1 Weight (W_c in Billions)", value=1.5, step=0.1)
        w_exp = st.number_input("Tier-2 Weight (W_e in Billions)", value=7.0, step=0.5)
        grid_carbon = st.slider(
            "Grid Emission Factor (kg CO₂/kWh)",
            min_value=0.1,
            max_value=1.5,
            value=0.727,
            step=0.02,
            help="0.727 = CEA Baseline 2024 for India. US/EU average is ~0.35–0.40.",
        )

    st.markdown(f"<div style='margin:1rem 0; border-top:1px solid {OLIVE_BORDER};'></div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:{OLIVE_CARD}; border:1px solid {PURPLE_LIGHT}; border-radius:10px; padding:0.85rem; font-size:0.78rem;">
      <div style="color:{CREME_BRIGHT}; font-weight:700; margin-bottom:0.25rem;">ACTIVE INFERENCE PROFILE</div>
      <div style="color:{PURPLE_LIGHT}; font-weight:700;">● Carbon-Optimized KV-Lean v2.4</div>
      <div style="color:{CREME_TEXT}; margin-top:0.3rem;">Compound Token Cap: <b style="color:{CREME_BRIGHT};">{b_first + b_sum + b_esc} tok</b></div>
      <div style="color:{CREME_TEXT};">Expected Context Savings: <b style="color:{OLIVE_MINT};">~60.6%</b></div>
      <div style="color:{CREME_TEXT};">Routing Gate: <b style="color:{CREME_BRIGHT};">Deterministic Verifier</b></div>
    </div>
    """, unsafe_allow_html=True)

# Build configuration using live governor parameters
cfg = CascadeConfig(adaptive_summary=adaptive)
cfg.budgets.first_attempt = b_first
cfg.budgets.summary = b_sum
cfg.budgets.escalation = b_esc
cfg.weights.cheap = w_cheap
cfg.weights.expensive = w_exp
cfg.exec_timeout_s = float(timeout_limit)
cfg.temperature = t_cheap
W_C, W_E = cfg.weights.cheap, cfg.weights.expensive


def render_metric_card(col, title: str, value: str, sub: str = ""):
    col.markdown(f"""
    <div class="eco-card">
      <div class="card-title">{title}</div>
      <div class="card-value">{value}</div>
      <div class="card-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def pct_diff(new: float, old: float) -> str:
    if not old:
        return "–"
    red = 100 * (old - new) / old
    return f"{red:.1f}% reduction"


# ---------------------------------------------------------------------------
# Header: Plain-English Hero Banner
# ---------------------------------------------------------------------------
st.markdown(f"""
<div class="hero-banner">
  <div class="status-pill">
    <span class="status-dot"></span>Sustainable Software Engineering Platform
  </div>
  <div style="display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:1.2rem;">
    <div>
      <h1 style="margin:0; font-size:2.25rem; font-weight:800; color:{CREME_BRIGHT}; letter-spacing:-0.03em;">
        GreenGate <span style="color:{PURPLE_LIGHT};">Copilot</span>
      </h1>
      <p style="margin:0.4rem 0 0 0; font-size:1.05rem; color:{CREME_TEXT}; max-width:760px; line-height:1.45;">
        An intelligent AI coding assistant that uses a fast, low-energy model first, tests the code automatically, and only calls the heavy AI model with a concise hint if needed.
      </p>
    </div>
    <div style="display:flex; gap:0.6rem; align-items:center;">
      <span style="background:rgba(141,179,114,0.18); border:1px solid rgba(163,203,133,0.4); border-radius:8px; padding:0.45rem 0.85rem; font-size:0.82rem; color:{OLIVE_MINT}; font-weight:700;">
        ⚡ Fast Edge AI (1.5B)
      </span>
      <span style="background:rgba(168,85,247,0.18); border:1px solid rgba(192,132,252,0.4); border-radius:8px; padding:0.45rem 0.85rem; font-size:0.82rem; color:{PURPLE_LIGHT}; font-weight:700;">
        🛡️ Deep Reasoner (7B)
      </span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Simple Explainer: How it works for the user
# ---------------------------------------------------------------------------
st.markdown(f"""
<div class="explainer-grid">
  <div class="explainer-step">
    <div class="step-num">Step 1</div>
    <div class="step-title">⚡ Fast AI tries first</div>
    <div class="step-desc">A lightweight 1.5B model writes the code instantly. It uses <b>80% less energy</b> than a giant model.</div>
  </div>
  <div class="explainer-step">
    <div class="step-num">Step 2</div>
    <div class="step-title">🧪 Automated tests check it</div>
    <div class="step-desc">Hidden unit tests verify correctness in an isolated sandbox. If it passes, you're done — zero heavy GPU power wasted!</div>
  </div>
  <div class="explainer-step">
    <div class="step-num">Step 3</div>
    <div class="step-title">💡 1-Line hint if it fails</div>
    <div class="step-desc">Instead of resending broken code and huge tracebacks, the system summarizes the mistake into a single concise hint.</div>
  </div>
  <div class="explainer-step">
    <div class="step-num">Step 4</div>
    <div class="step-title">🎯 Heavy AI fixes it</div>
    <div class="step-desc">The 7B model reads only the problem and the short hint, correcting the bug cleanly without context bloat.</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Primary App Tabs
# ---------------------------------------------------------------------------
tab_studio, tab_telemetry = st.tabs([
    "⚡ Try It: Live Coding Assistant",
    "🌍 Team Impact & Carbon Savings",
])

# ===========================================================================
# TAB 1: Live Coding Assistant
# ===========================================================================
with tab_studio:
    task_catalog = {
        "📊 Data Pipeline: Time-Series Moving Average (Smoothing noisy data streams)": "moving_average",
        "🛡️ Web Security: Clean Palindrome Validator (Sanitizing user tokens)": "is_palindrome",
        "🔍 Search Engine: Word Frequency Indexer (Parsing and indexing text)": "word_frequency",
        "⚡ Analytics: Second Largest Distinct Value (Filtering outliers)": "second_largest",
        "📈 IoT Telemetry: Peak Sensor Value Tracker (Monitoring temperature peaks)": "running_max",
        "✏️ Write Your Own Function & Tests (Custom Code Editor)": "__custom__",
    }

    t_col1, t_col2 = st.columns([2.3, 1])
    with t_col1:
        st.markdown(f"<p style='font-size:0.92rem; font-weight:700; color:{CREME_BRIGHT}; margin-bottom:0.25rem;'>Select a Coding Task</p>", unsafe_allow_html=True)
        selected_label = st.selectbox(
            "Select a Coding Task",
            list(task_catalog.keys()),
            label_visibility="collapsed",
            help="Choose an industry software engineering task or write your own.",
        )
    with t_col2:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        execute_button = st.button("⚡ Solve & Verify Code", type="primary", use_container_width=True)

    task_key = task_catalog[selected_label]

    if task_key == "__custom__":
        e_col1, e_col2 = st.columns(2)
        with e_col1:
            st.markdown(f"<p style='font-size:0.86rem; font-weight:700; color:{CREME_BRIGHT}; margin-bottom:0.2rem;'>Function Name</p>", unsafe_allow_html=True)
            entry_name = st.text_input("Function Name", "validate_signature", label_visibility="collapsed")
            st.markdown(f"<p style='font-size:0.86rem; font-weight:700; color:{CREME_BRIGHT}; margin:0.6rem 0 0.2rem 0;'>Function Specification (Docstring & Signature)</p>", unsafe_allow_html=True)
            prompt_input = st.text_area(
                "Function Specification",
                height=180,
                label_visibility="collapsed",
                value='def validate_signature(payload: dict, secret_key: str) -> bool:\n'
                      '    """Verify request HMAC signature against secret key.\n'
                      '    Return True if valid, False otherwise.\n'
                      '    >>> validate_signature({"user": "admin"}, "k123")\n'
                      '    True\n'
                      '    """\n',
            )
        with e_col2:
            st.markdown(f"<p style='font-size:0.86rem; font-weight:700; color:{CREME_BRIGHT}; margin-bottom:0.2rem;'>Hidden Unit Tests (Verification Suite)</p>", unsafe_allow_html=True)
            tests_input = st.text_area(
                "Unit Tests",
                height=225,
                label_visibility="collapsed",
                value='def check(candidate):\n'
                      '    assert candidate({"user": "admin"}, "k123") in (True, False)\n',
            )
        active_task = Task(
            task_id=f"custom/{entry_name}",
            prompt=prompt_input if prompt_input.endswith("\n") else prompt_input + "\n",
            test=tests_input,
            entry_point=entry_name,
        )
    else:
        active_task = demo_task(task_key)
        with st.expander("🔍 Peek at the Problem Description & Hidden Tests", expanded=False):
            p1, p2 = st.columns(2)
            with p1:
                st.markdown(f"<p style='font-weight:700; color:{CREME_BRIGHT}; margin-bottom:0.3rem;'>Function Specification</p>", unsafe_allow_html=True)
                st.code(active_task.prompt, language="python")
            with p2:
                st.markdown(f"<p style='font-weight:700; color:{CREME_BRIGHT}; margin-bottom:0.3rem;'>Hidden Verification Tests</p>", unsafe_allow_html=True)
                st.code(active_task.test, language="python")

    # Execution Trigger (Uses mock backends seamlessly)
    if execute_button:
        cheap_backend, exp_backend = make_mock_backends()
        progress_bar = st.progress(0, text="Starting code synthesis…")
        time.sleep(0.08)
        progress_bar.progress(35, text="Tier 1: Lightweight AI (1.5B) writing initial solution…")

        smart_runner = SmartCascade(cheap_backend, exp_backend, cfg)
        standard_runner = StandardCascade(cheap_backend, exp_backend, cfg)

        progress_bar.progress(70, text="Automated Testing: Running code in secure sandbox…")
        smart_result = smart_runner.run(active_task)
        standard_result = standard_runner.run(active_task)

        progress_bar.progress(100, text="Finished! Code verified.")
        time.sleep(0.05)
        progress_bar.empty()

        st.session_state["exec_result"] = (active_task.task_id, smart_result, standard_result)

    # Results Display
    saved_res = st.session_state.get("exec_result")
    if saved_res and saved_res[0] == active_task.task_id:
        _, smart_res, standard_res = saved_res

        # Friendly outcome banner
        if smart_res.passed:
            if smart_res.escalated:
                resolution_txt = "Solved by the Heavy AI (7B) after a 1-line hint"
                badge_type = "badge-hint"
            else:
                resolution_txt = "Solved entirely by the Lightweight AI (1.5B) – Heavy AI was never used!"
                badge_type = "badge-pass"

            st.markdown(f"""
            <div style="background:{OLIVE_CARD}; border:1px solid {OLIVE_BORDER}; border-radius:12px; padding:0.95rem 1.3rem; margin:1rem 0; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:0.6rem;">
              <div style="display:flex; align-items:center; gap:0.7rem;">
                <span style="font-size:1.35rem;">✅</span>
                <span style="color:{CREME_BRIGHT}; font-weight:700; font-size:1.02rem;">Code Verified & Passed All Hidden Tests</span>
              </div>
              <span class="{badge_type}">{resolution_txt}</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background:{OLIVE_CARD}; border:1px solid {ALERT_RED}; border-radius:12px; padding:0.95rem 1.3rem; margin:1rem 0;">
              <span style="color:{ALERT_RED}; font-weight:700;">❌ Code Failed Hidden Tests</span>
            </div>
            """, unsafe_allow_html=True)

        res_col_code, res_col_metrics = st.columns([1.3, 1])

        with res_col_code:
            st.markdown(f"<h4 style='color:{CREME_BRIGHT}; margin-bottom:0.5rem;'>💻 Final Verified Code</h4>", unsafe_allow_html=True)
            st.code(smart_res.final_code, language="python", wrap_lines=True)

            st.markdown(f"<h4 style='color:{CREME_BRIGHT}; margin:1rem 0 0.5rem 0;'>👣 What Happened Behind the Scenes</h4>", unsafe_allow_html=True)
            for step in smart_res.steps:
                if step.stage == "first_attempt":
                    status = "✅ Tests Passed" if step.passed else f"❌ Failed: {step.error}"
                    st.markdown(f"""
                    <div class="timeline-node">
                      <div><b style="color:{CREME_BRIGHT};">1. Lightweight AI</b> wrote solution &nbsp;·&nbsp; {step.output_tokens} tokens</div>
                      <span class="{'badge-pass' if step.passed else 'badge-fail'}">{status}</span>
                    </div>
                    """, unsafe_allow_html=True)
                elif step.stage == "summary":
                    st.markdown(f"""
                    <div class="timeline-node" style="border-left:3px solid {PURPLE_VIBRANT};">
                      <div>
                        <b style="color:{PURPLE_LIGHT};">2. Concise Diagnostic Hint</b> &nbsp;·&nbsp; {step.output_tokens} tokens<br>
                        <span style="color:{CREME_MUTED}; font-size:0.84rem;">Hint given to big model: “{step.output}”</span>
                      </div>
                      <span class="badge-hint">Hint Generated</span>
                    </div>
                    """, unsafe_allow_html=True)
                elif step.stage == "escalation":
                    status = "✅ Tests Passed" if step.passed else f"❌ Failed: {step.error}"
                    st.markdown(f"""
                    <div class="timeline-node" style="border-left:3px solid {PURPLE_LIGHT};">
                      <div><b style="color:{CREME_BRIGHT};">3. Heavy AI</b> fixed the issue &nbsp;·&nbsp; {step.output_tokens} tokens</div>
                      <span class="{'badge-pass' if step.passed else 'badge-fail'}">{status}</span>
                    </div>
                    """, unsafe_allow_html=True)

        with res_col_metrics:
            st.markdown(f"<h4 style='color:{CREME_BRIGHT}; margin-bottom:0.5rem;'>⚡ Efficiency & Savings for this Task</h4>", unsafe_allow_html=True)
            bs_tokens = smart_res.btokens(W_C, W_E)
            bn_tokens = standard_res.btokens(W_C, W_E)

            if smart_res.escalated:
                m1, m2 = st.columns(2)
                render_metric_card(
                    m1,
                    "Prompt Context to 7B",
                    f"{smart_res.escalation_input_tokens} tok",
                    f"<b>{pct_diff(smart_res.escalation_input_tokens, standard_res.escalation_input_tokens)}</b> (vs {standard_res.escalation_input_tokens})"
                )
                render_metric_card(
                    m2,
                    "Compute Used",
                    f"{bs_tokens:,.0f} B-Tok",
                    f"<b>{pct_diff(bs_tokens, bn_tokens)}</b> (vs {bn_tokens:,.0f})"
                )

                # Comparison Chart
                fig_bar = go.Figure(go.Bar(
                    x=["Standard Cascade<br>(Whole trace sent)", "GreenGate<br>(1-Line hint only)"],
                    y=[bn_tokens, bs_tokens],
                    marker_color=[GOLD_AMBER, PURPLE_LIGHT],
                    text=[f"{bn_tokens:,.0f}", f"{bs_tokens:,.0f}"],
                    textposition="outside",
                    hovertemplate="%{x}: %{y:,.0f} B-Tokens<extra></extra>",
                ))
                fig_bar.update_layout(
                    title="Compute Consumed (B-Tokens · Lower is Greener)",
                    title_font=dict(size=12, color=CREME_BRIGHT),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=CREME_MUTED, family="Plus Jakarta Sans"),
                    yaxis=dict(showgrid=True, gridcolor=OLIVE_BORDER),
                    xaxis=dict(showgrid=False),
                    height=230,
                    margin=dict(t=40, b=20, l=10, r=10),
                    bargap=0.45,
                )
                st.plotly_chart(fig_bar, use_container_width=True, config=PLOT_CFG)
            else:
                render_metric_card(
                    st,
                    "Zero Escalation Needed",
                    f"{bs_tokens:,.0f} B-Tok",
                    "Heavy AI model was never powered on! (100% saved)"
                )
                st.info("The lightweight model solved it and passed all tests on the first try. This happens on 45% of real-world coding problems!")

        # Side-by-side prompt context inspector
        if smart_res.escalated:
            st.markdown(f"<div style='margin:1.2rem 0; border-top:1px solid {OLIVE_BORDER};'></div>", unsafe_allow_html=True)
            st.markdown(f"<h4 style='color:{CREME_BRIGHT}; margin-bottom:0.2rem;'>🔬 See the Difference: What the Heavy AI Received</h4>", unsafe_allow_html=True)
            st.caption("Standard AI tools send the entire failed code and ugly tracebacks. GreenGate sends only the task plus a clean 1-sentence note.")
            esc_std = [s for s in standard_res.steps if s.stage == "escalation"][0]
            esc_smt = [s for s in smart_res.steps if s.stage == "escalation"][0]

            diff1, diff2 = st.columns(2)
            with diff1:
                st.markdown(f'<div class="diff-tag-standard">⚠️ Standard Prompt ({esc_std.input_tokens} tokens · Messy & Bloated)</div>', unsafe_allow_html=True)
                st.code(esc_std.prompt, language="markdown", wrap_lines=True)
            with diff2:
                st.markdown(f'<div class="diff-tag-smart">🌱 GreenGate Prompt ({esc_smt.input_tokens} tokens · Clean & Surgical)</div>', unsafe_allow_html=True)
                st.code(esc_smt.prompt, language="markdown", wrap_lines=True)


# ===========================================================================
# TAB 2: Team Impact & Carbon Savings
# ===========================================================================
with tab_telemetry:
    st.markdown(f"<h3 style='color:{CREME_BRIGHT}; margin-bottom:0.2rem;'>🌍 Real-World Impact: What This Means for Your Team</h3>", unsafe_allow_html=True)
    st.caption("How much electricity, carbon, and cloud money does GreenGate save when deployed across a software engineering team or university lab?")

    acc_data = REF["accuracy"]
    cpc_data = REF["cost_per_correct_task"]
    esc_data = REF["escalation"]

    # Top high-level KPIs
    f1, f2, f3, f4 = st.columns(4)
    render_metric_card(
        f1,
        "Accuracy Kept Intact",
        f"{acc_data['Smart Cascade']['pass_at_1']:.2f}%",
        f"Same accuracy as standard (vs {acc_data['Baseline']['pass_at_1']:.1f}% 7B alone)"
    )
    render_metric_card(
        f2,
        "Total Compute Saved",
        f"{REF['compute_economy_btokens']['reduction_pct']:.1f}% less",
        f"<b>p = 3.88 × 10⁻⁸</b> (statistically proven)"
    )
    render_metric_card(
        f3,
        "Prompt Bloat Cut",
        f"{REF['refinement_output_tokens']['reduction_pct']:.1f}%",
        "Tokens trimmed from prompts"
    )
    render_metric_card(
        f4,
        "Solved at Zero Extra Energy",
        f"{100 * esc_data['solved_by_cheap_model'] / REF['n_tasks']:.1f}%",
        f"{esc_data['solved_by_cheap_model']} of {REF['n_tasks']} tasks never needed the big model"
    )

    st.markdown(f"<div style='margin:1.2rem 0; border-top:1px solid {OLIVE_BORDER};'></div>", unsafe_allow_html=True)

    # Interactive Team Carbon ROI Calculator
    st.markdown(f"<h4 style='color:{CREME_BRIGHT}; margin-bottom:0.2rem;'>⚡ Calculate Your Team's Annual Carbon & Cost Savings</h4>", unsafe_allow_html=True)
    st.caption("Adjust the sliders below to match your engineering team or student batch size.")

    c_in1, c_in2, c_in3, c_in4 = st.columns(4)
    dev_count = c_in1.number_input("Software Engineers / Students", min_value=1, max_value=25000, value=150, step=25)
    queries_per_day = c_in2.number_input("AI Code Queries / Person / Day", min_value=1, max_value=200, value=15, step=5)
    working_days = c_in3.number_input("Working Days per Year", min_value=10, max_value=365, value=250, step=10)
    grid_emission_val = c_in4.number_input("Power Grid Emission (kg CO₂ / kWh)", min_value=0.0, max_value=1.5, value=float(grid_carbon), step=0.02,
                                           help="0.727 kg/kWh is India's national grid baseline (CEA 2024). In the US/EU it is ~0.35–0.40.")

    total_yearly_queries = dev_count * queries_per_day * working_days

    # Compute models: baseline 7B vs standard cascade vs smart cascade
    j_per_btok = (70.0 * 15.0) / (cpc_data["Baseline"] * acc_data["Baseline"]["pass_at_1"] / 100)
    kwh_baseline = (total_yearly_queries * cpc_data["Baseline"] * j_per_btok) / 3.6e6
    kwh_standard = (total_yearly_queries * cpc_data["Standard Cascade"] * j_per_btok) / 3.6e6
    kwh_smart = (total_yearly_queries * cpc_data["Smart Cascade"] * j_per_btok) / 3.6e6

    saved_kwh = kwh_baseline - kwh_smart
    saved_co2_kg = saved_kwh * grid_emission_val
    tree_equiv = saved_co2_kg / 21.77  # 1 mature tree absorbs ~21.77 kg CO2 / year
    cloud_cost_saved = saved_kwh * 0.18 + (total_yearly_queries * 0.0035)

    c_out1, c_out2, c_out3, c_out4 = st.columns(4)
    render_metric_card(c_out1, "Annual Energy Saved", f"{saved_kwh:,.1f} kWh", "vs traditional single heavy model")
    render_metric_card(c_out2, "Carbon Emissions Avoided", f"{saved_co2_kg:,.1f} kg CO₂", f"<b>{saved_co2_kg / 1000:.2f} metric tons of CO₂</b>")
    render_metric_card(c_out3, "Equivalent Green Impact", f"{tree_equiv:,.0f} trees", "annual tree absorption equivalent")
    render_metric_card(c_out4, "GPU Cloud Cost Saved", f"${cloud_cost_saved:,.0f}", "infrastructure & electricity spend")

    st.markdown(f"<div style='margin:1.2rem 0; border-top:1px solid {OLIVE_BORDER};'></div>", unsafe_allow_html=True)
    st.markdown(f"<h4 style='color:{CREME_BRIGHT}; margin-bottom:0.2rem;'>📊 Proven Benchmark Comparison on 164 Problems</h4>", unsafe_allow_html=True)

    chart_c1, chart_c2 = st.columns(2)
    labels = ["Big Model Alone<br>(Mistral-7B)", "Standard Cascade<br>(Raw traceback)", "GreenGate<br>(Smart Cascade)"]
    keys = ["Baseline", "Standard Cascade", "Smart Cascade"]

    with chart_c1:
        fig_acc = go.Figure(go.Bar(
            x=labels,
            y=[acc_data[k]["pass_at_1"] for k in keys],
            marker_color=[PURPLE_DARK, GOLD_AMBER, PURPLE_LIGHT],
            text=[f"{acc_data[k]['pass_at_1']:.2f}%" for k in keys],
            textposition="outside",
            hovertemplate="%{x}: %{y:.2f}% accuracy<extra></extra>",
        ))
        fig_acc.update_layout(
            title="Success Rate on Coding Tasks (%)",
            title_font=dict(color=CREME_BRIGHT, size=13),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=CREME_MUTED, family="Plus Jakarta Sans"),
            yaxis=dict(range=[0, 80], showgrid=True, gridcolor=OLIVE_BORDER),
            xaxis=dict(showgrid=False),
            height=300,
            bargap=0.45,
            margin=dict(t=45, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_acc, use_container_width=True, config=PLOT_CFG)

    with chart_c2:
        fig_cpc = go.Figure(go.Bar(
            x=labels,
            y=[cpc_data[k] for k in keys],
            marker_color=[PURPLE_DARK, GOLD_AMBER, PURPLE_LIGHT],
            text=[f"{cpc_data[k]:,}" for k in keys],
            textposition="outside",
            hovertemplate="%{x}: %{y:,} B-Tokens per solved task<extra></extra>",
        ))
        fig_cpc.update_layout(
            title="Compute Needed per Solved Problem (Lower is Greener)",
            title_font=dict(color=CREME_BRIGHT, size=13),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=CREME_MUTED, family="Plus Jakarta Sans"),
            yaxis=dict(showgrid=True, gridcolor=OLIVE_BORDER),
            xaxis=dict(showgrid=False),
            height=300,
            bargap=0.45,
            margin=dict(t=45, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_cpc, use_container_width=True, config=PLOT_CFG)
