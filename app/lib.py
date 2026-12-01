"""Shared loaders and helpers for the SecondLook Streamlit app."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from secondlook import modeling as M                      # noqa: E402
from secondlook.explain import Explainer, label_of        # noqa: E402
from secondlook import letters as L                       # noqa: E402
from secondlook import path as P                          # noqa: E402
from secondlook import personas as PE                     # noqa: E402

BUNDLE = ROOT / "app" / "demo_data"
STATIC = ROOT / "app" / "static"

# Brand palette (SecondLook web UI guide)
BRAND = {
    "navy": "#0A2E52", "teal": "#21A6B8", "teal_dark": "#1A8A99", "green": "#10B981", "amber": "#F59E0B",
    "red": "#EF4444", "slate": "#64748B", "slate_light": "#94A3B8", "border": "#E2E8F0", "surface": "#F4F7F9",
    "blue": "#3B82C4",
}

LINE = "#64748B"                                          # chart reference lines, readable on light and dark
CATEGORICAL = [BRAND["blue"], BRAND["teal"], BRAND["amber"], BRAND["slate_light"], BRAND["green"]]

# decision -> (label, text colour on light, text colour on dark, background)
DECISION_STYLE = {
    "approve": ("Approve", "#047857", "#34D399", "rgba(16, 185, 129, 0.14)"),
    "under_review": ("Under review", "#B45309", "#FBBF24", "rgba(245, 158, 11, 0.16)"),
    "decline": ("Decline", "#B91C1C", "#F87171", "rgba(239, 68, 68, 0.14)"),
}

# Pages and who sees them. key -> (file, title, icon, one line for the Home page)
PAGES = {
    "home": ("views/0_Home.py", "Home", ":material/home:", ""),
    "dashboard": ("views/1_Portfolio_Dashboard.py", "Portfolio Dashboard", ":material/monitoring:",
                  "How the model performs across the whole portfolio, with a live cutoff and profit simulator, and the borrower personas."),
    "review": ("views/2_Applicant_Review.py", "Applicant Review", ":material/person_search:",
               "What a loan officer sees for one applicant: score, decision, SHAP reasons, path to approval and the drafted letter."),
    "model_card": ("views/3_Model_Card.py", "Model Card", ":material/description:",
                   "How the model was trained and evaluated, its limitations, and fairness checks."),
    "analyst": ("views/4_AI_Analyst.py", "AI Analyst", ":material/forum:",
                "Ask a question in plain English; Claude answers with SQL and SecondLook's own tools, and shows its work."),
}
ROLES = {"Loan officer": ["home", "review", "analyst"], "Manager": list(PAGES)}


def current_role() -> str:
    return "Manager" if st.session_state.get("manager") else "Loan officer"


def is_manager() -> bool:
    """AI cost and token figures are shown in the manager view only."""
    return current_role() == "Manager"


def is_night() -> bool:
    return bool(st.session_state.get("night"))


# Brand colours as light-dark() pairs: night mode sets color-scheme: dark on the page and the browser picks the second.
_PALETTE = {
    "HEAD": ("#0A2E52", "#E8EEF5"), "MUTED": ("#64748B", "#94A3B8"), "CARD": ("#FFFFFF", "#11263D"),
    "BORDER": ("#E2E8F0", "#24425F"), "SURFACE": ("#F4F7F9", "#0E2136"), "ACCENT": ("#21A6B8", "#2CC3D6"),
    "ACCENT_HOVER": ("#1A8A99", "#5FD3E2"), "OUTLINE": ("#0A2E52", "#CBD5E1"), "SHADOW": ("rgba(10, 46, 82, 0.08)", "rgba(0, 0, 0, 0.35)"),
}

_CSS = """
<style>
h1, h2, h3, h4, h5, h6 { color: HEAD !important; }
h1 { letter-spacing: -0.02em; line-height: 1.15 !important; }

/* metric tiles as cards */
[data-testid="stMetric"] { background: CARD; border: 1px solid BORDER; border-radius: 12px; padding: 14px 16px;
  transition: box-shadow .2s ease, border-color .2s ease; }
[data-testid="stMetric"]:hover { box-shadow: 0 10px 25px -5px SHADOW; }
[data-testid="stMetricLabel"] p { font-size: 0.75rem !important; font-weight: 600 !important; text-transform: uppercase;
  letter-spacing: 0.05em; color: MUTED !important; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { white-space: normal !important; overflow: visible !important;
  text-overflow: clip !important; line-height: 1.35 !important; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; color: HEAD; font-weight: 600;
  font-size: clamp(1.25rem, 1.7vw, 2.1rem) !important; }
[data-testid="stMainBlockContainer"] { padding-top: 2.5rem; }

/* night mode and manager view toggles, pinned in the header strip (left of Streamlit's own icons) */
.st-key-topbar { position: fixed; top: 0.7rem; right: 11rem; z-index: 1000001; width: auto !important; }
.st-key-topbar label p { font-size: 0.875rem !important; font-weight: 600; white-space: nowrap; color: HEAD !important; }
@media (max-width: 760px) { .st-key-topbar { position: static; } }

/* markdown tables */
[data-testid="stMarkdownContainer"] table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
[data-testid="stMarkdownContainer"] th { font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;
  color: MUTED; background: SURFACE; }
[data-testid="stMarkdownContainer"] th, [data-testid="stMarkdownContainer"] td { border: 1px solid BORDER !important; }
[data-testid="stMarkdownContainer"] thead:not(:has(th:not(:empty))) { display: none; }

/* tabs as large pill buttons, so the second tab is hard to miss */
[data-baseweb="tab-list"] { gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }
button[data-baseweb="tab"] { height: auto !important; padding: 9px 22px !important; border: 1.5px solid BORDER !important;
  border-radius: 999px !important; background: CARD !important; transition: border-color .2s ease, background .2s ease; }
button[data-baseweb="tab"] p { font-size: 1rem !important; font-weight: 600 !important; color: HEAD !important; }
button[data-baseweb="tab"]:hover { border-color: ACCENT !important; }
button[data-baseweb="tab"][aria-selected="true"] { background: ACCENT !important; border-color: ACCENT !important;
  box-shadow: 0 4px 12px rgba(33, 166, 184, 0.25); }
button[data-baseweb="tab"][aria-selected="true"] p { color: #FFFFFF !important; }

/* buttons: teal primary with shadow, outlined secondary */
button[data-testid="stBaseButton-primary"] { box-shadow: 0 4px 12px rgba(33, 166, 184, 0.25); border-radius: 8px; }
button[data-testid="stBaseButton-primary"]:hover { background: ACCENT_HOVER !important; border-color: ACCENT_HOVER !important; }
button[data-testid="stBaseButton-secondary"] { border: 1.5px solid OUTLINE !important; color: OUTLINE !important;
  background: transparent !important; border-radius: 8px; }
button[data-testid="stBaseButton-secondary"]:hover { border-color: ACCENT_HOVER !important; color: ACCENT_HOVER !important;
  background: rgba(33, 166, 184, 0.08) !important; }
button[data-testid^="stBaseButton"]:disabled { opacity: 0.4; cursor: not-allowed; box-shadow: none; }
button:focus-visible, input:focus-visible, textarea:focus-visible, a:focus-visible {
  box-shadow: 0 0 0 3px rgba(33, 166, 184, 0.3) !important; outline: none !important; }

/* page links as cards */
[data-testid="stPageLink-NavLink"] { display: flex; width: 100%; border: 1px solid BORDER; border-radius: 12px; padding: 10px 14px;
  background: CARD; transition: box-shadow .2s ease, border-color .2s ease; }
[data-testid="stPageLink-NavLink"]:hover { border-color: ACCENT; box-shadow: 0 10px 25px -5px SHADOW; }
[data-testid="stPageLink-NavLink"] p { font-weight: 600; color: HEAD; }

[data-testid="stExpander"] details { border-radius: 12px; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: MUTED; opacity: 1 !important; }

.sl-badge { display: inline-block; padding: 3px 12px; border-radius: 999px; font-family: Inter, sans-serif; font-size: 0.8rem;
  font-weight: 600; letter-spacing: 0.02em; vertical-align: middle; }
.sl-step { font-family: Montserrat, sans-serif; font-weight: 700; color: ACCENT; font-size: 0.8rem; letter-spacing: 0.05em; }
</style>
"""


_STYLE = _CSS
for _token, (_light, _dark) in sorted(_PALETTE.items(), key=lambda kv: -len(kv[0])):   # ACCENT_HOVER before ACCENT
    _STYLE = _STYLE.replace(_token, f"light-dark({_light}, {_dark})")


# Night mode: Streamlit's theme stays light (it can't be switched from code), so this repaints what it draws.
_NIGHT = """
<style>
.stApp, .stApp *, [data-testid="stSidebar"], [data-baseweb="popover"], [data-baseweb="tooltip"] { color-scheme: dark !important; }
.stApp, [data-testid="stHeader"], [data-testid="stBottomBlockContainer"], [data-testid="stBottom"] > div {
  background: #0B1B2E !important; color: #E2E8F0; }
[data-testid="stSidebar"], [data-testid="stSidebarContent"] { background: #0E2136 !important; }
[data-testid="stSidebarNavLink"] span, [data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"],
[data-testid="stHeader"] *, label p, [data-testid="stExpander"] summary * { color: #E2E8F0 !important; }
[data-testid="stSidebarNavLink"][aria-current="page"], [data-testid="stSidebarNavLink"]:hover { background: #17324F !important; }
[data-testid="stSidebarNavSeparator"], hr { border-color: #24425F !important; }

/* inputs, menus, chat */
[data-baseweb="input"], [data-baseweb="input"] > div, [data-baseweb="select"] > div, [data-baseweb="textarea"], textarea, input,
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea {
  background: #11263D !important; color: #E2E8F0 !important; border-color: #24425F !important; }
textarea::placeholder, input::placeholder { color: #7C93AD !important; opacity: 1 !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="menu"] { background: #11263D !important; color: #E2E8F0 !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background: #17324F !important; }
[data-baseweb="tooltip"] > div, [data-baseweb="tooltip"] div { background: #17324F !important; color: #E2E8F0 !important; }
[data-testid="stChatMessage"] { background: #11263D !important; }
[data-testid="stExpander"] details, [data-testid="stVerticalBlock"] { border-color: #24425F !important; }
label[data-baseweb="checkbox"]:has(input:not(:checked)) > div:first-child { background: #24425F !important; }  /* toggle off */
label[data-baseweb="radio"]:has(input:not(:checked)) > div:first-child { background: #11263D !important; border: 1.5px solid #4B6A88 !important; }
label[data-baseweb="radio"]:has(input:not(:checked)) > div:first-child > div { background: transparent !important; }
[data-testid="stMetricDelta"] { filter: brightness(1.9); }                 /* keeps green or red, readable on navy */
[data-testid="stCode"] pre, [data-testid="stCode"] code, code { background: #0E2136 !important; color: #CBD5E1 !important; }

/* alerts keep their colour, in lighter text */
[data-testid="stAlertContentInfo"] * { color: #7DD3E0 !important; }
[data-testid="stAlertContentWarning"] * { color: #FCD34D !important; }
[data-testid="stAlertContentSuccess"] * { color: #6EE7B7 !important; }
[data-testid="stAlertContentError"] * { color: #FCA5A5 !important; }

/* charts and tables Streamlit draws for a light page */
[data-testid="stPlotlyChart"] text { fill: #CBD5E1 !important; }
[data-testid="stPlotlyChart"] .gridlayer path, [data-testid="stPlotlyChart"] .zerolinelayer path { stroke: #24425F !important; }
[data-testid="stPlotlyChart"] .bg { fill: transparent !important; }
[data-testid="stPlotlyChart"] .main-svg { background: transparent !important; }
[data-testid="stPlotlyChart"] .legend .bg { fill: transparent !important; }
[data-testid="stDataFrame"] { filter: invert(0.9) hue-rotate(180deg); }        /* drawn on a canvas: CSS can't recolour cells */
</style>
"""


def page_setup(title: str | None = None):
    """Page config, logo and brand styles. Call once at the top of every page."""
    st.set_page_config(page_title=f"{title} · SecondLook" if title else "SecondLook · Second review. Smarter decisions.",
                       page_icon=str(STATIC / "favicon.png"), layout="wide")
    st.logo(logo("horizontal"), icon_image=logo("icon"), size="large")
    st.markdown(_STYLE + (_NIGHT if is_night() else ""), unsafe_allow_html=True)


def logo(kind: str) -> str:
    """Logo file (icon, horizontal or full); night mode uses a copy with the navy lightened (made by flipping lightness)."""
    return str(STATIC / f"logo_{kind}{'_dark' if is_night() else ''}.png")


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    import lightgbm as lgb
    # Load from a string with normalised line endings: a CRLF copy of the file (e.g. a Windows checkout) crashes LightGBM
    model_str = (BUNDLE / "model.txt").read_bytes().decode("utf-8").replace("\r\n", "\n")
    booster = lgb.Booster(model_str=model_str)
    meta = json.loads((BUNDLE / "model_meta.json").read_text())
    return booster, meta, Explainer(booster)


@st.cache_data(show_spinner=False)
def load_portfolio() -> pd.DataFrame:
    return pd.read_parquet(BUNDLE / "portfolio.parquet")


@st.cache_data(show_spinner=False)
def load_applicants() -> pd.DataFrame:
    return pd.read_parquet(BUNDLE / "applicants.parquet")


@st.cache_data(show_spinner=False)
def load_letters() -> dict:
    path = BUNDLE / "letters.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data(show_spinner=False)
def load_audits() -> dict:
    """Independent faithfulness and tone audits of the pre-drafted letters (src/secondlook/letter_audit.py)."""
    path = BUNDLE / "audits.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data(show_spinner=False)
def load_personas() -> pd.DataFrame:
    """Not-approved test applicants with their persona and PCA map position (notebooks/09_personas.ipynb)."""
    return pd.read_parquet(BUNDLE / "personas.parquet")


@st.cache_data(show_spinner=False)
def load_fairness() -> dict:
    """Fairness audit results saved by notebooks/08_fairness_audit.ipynb (tables, bootstrap gaps, fix experiment)."""
    return json.loads((BUNDLE / "fairness.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Scoring applicants...")
def score_applicants() -> pd.DataFrame:
    """PD and decision for every applicant in the bundle."""
    booster, meta, _ = load_model()
    apps = load_applicants()
    X = M.prepare_X(apps, meta["features"], meta["categorical"], meta["categories"])
    out = apps[["SK_ID_CURR", "TARGET", "AMT_CREDIT", "AMT_ANNUITY", "CREDIT_TERM", "HAS_BUREAU_HISTORY"]].copy()
    out["PD"] = booster.predict(X)
    out["DECISION"] = out["PD"].map(lambda p: L.decision_for(p, meta["cutoff"]))
    return out


def applicant_X(sid: int) -> pd.DataFrame:
    _, meta, _ = load_model()
    apps = load_applicants()
    row = apps[apps["SK_ID_CURR"] == sid]
    return M.prepare_X(row, meta["features"], meta["categorical"], meta["categories"])


@st.cache_data(show_spinner=False)
def explain_applicant(sid: int) -> dict:
    _, _, explainer = load_model()
    return explainer.explain(applicant_X(sid))


@st.cache_data(show_spinner=False)
def path_for(sid: int) -> dict:
    """Re-scored path to approval for one applicant (see src/secondlook/path.py)."""
    booster, meta, _ = load_model()
    apps = load_applicants()
    return P.path_to_approval(apps[apps["SK_ID_CURR"] == sid], booster, meta, meta["cutoff"])


def api_key_available() -> bool:
    """True if a Claude API key is set (Streamlit secrets in the cloud, or .env locally)."""
    try:
        if "ANTHROPIC_API_KEY" in st.secrets:
            os.environ.setdefault("ANTHROPIC_API_KEY", st.secrets["ANTHROPIC_API_KEY"])
    except Exception:
        pass                     # no secrets file locally: fine
    if not os.getenv("ANTHROPIC_API_KEY"):
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def decision_badge(decision: str) -> str:
    text, light, dark, bg = DECISION_STYLE[decision]
    return f"<span class='sl-badge' style='color:light-dark({light}, {dark});background:{bg}'>{text}</span>"


def money(x: float) -> str:
    return f"{x:,.0f}"


def approvals_at_rate(y, score, rate):
    return M.approvals_at_default_rate(np.asarray(y), np.asarray(score), rate)[0]


def footer():
    st.divider()
    st.caption("SecondLook · Group 3 capstone, Uplift Code Camp · Data: Home Credit Default Risk (Kaggle). "
               "Demo on held-out test applicants; profit figures use stated assumptions, not real lender economics.")
