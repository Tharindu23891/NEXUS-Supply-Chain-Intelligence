import sys
import textwrap
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

# ============================================================
# PROJECT PATHS AND MODEL IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict import load_model, predict_late_delivery


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NEXUS | Supply Chain Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CONSTANTS
# ============================================================

CLASSIFICATION_THRESHOLD = 0.30  # display only; the model applies its own

FEATURE_COLUMNS = [
    "scheduled_shipping_days", "market", "order_region", "order_country",
    "customer_segment", "total_items", "total_quantity",
    "distinct_categories", "distinct_departments", "distinct_products",
    "total_sales", "total_revenue", "total_discount",
    "average_product_price", "order_year", "order_month", "order_day",
    "order_day_of_week", "order_hour",
]

SAMPLE_ROW = {
    "scheduled_shipping_days": 4, "market": "LATAM",
    "order_region": "Central America", "order_country": "Estados Unidos",
    "customer_segment": "Consumer", "total_items": 2, "total_quantity": 3,
    "distinct_categories": 2, "distinct_departments": 2,
    "distinct_products": 2, "total_sales": 500.0, "total_revenue": 450.0,
    "total_discount": 50.0, "average_product_price": 150.0,
    "order_year": 2017, "order_month": 6, "order_day": 15,
    "order_day_of_week": 3, "order_hour": 11,
}

NAV_ITEMS = {
    "Overview": "🏠  Overview",
    "Late Delivery Prediction": "🎯  Late Delivery Prediction",
    "Batch Prediction": "📂  Batch Prediction",
    "Model Insights": "🔍  Model Insights",
}


# ============================================================
# STYLING
# ============================================================

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    color-scheme: light;
    --navy: #0B1F3A;
    --navy-2: #12305A;
    --blue: #2563EB;
    --teal: #0EA5A4;
    --ink: #0F172A;
    --muted: #64748B;
    --line: #E2E8F0;
    --bg: #F4F7FB;
    --card: #FFFFFF;
    --danger: #DC2626;
    --danger-bg: #FEF2F2;
    --ok: #059669;
    --ok-bg: #ECFDF5;
}

html, body, [class*="css"], .stApp, .stMarkdown, button, input, select, textarea {
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif !important;
}

html, body { background: var(--bg) !important; color-scheme: light !important; }
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main {
    background: var(--bg) !important;
    color: var(--ink) !important;
    color-scheme: light;
}
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px; }

h1, h2, h3, h4 { color: var(--ink); letter-spacing: -0.01em; }
.stApp p, .stApp label, .stApp li { color: var(--ink); }
.stApp [data-testid="stCaptionContainer"] p { color: var(--muted); }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--navy) 0%, var(--navy-2) 100%);
    color-scheme: dark;
    border-right: none;
    box-shadow: 8px 0 28px rgba(11,31,58,.16);
    width: 18.5rem !important;
    min-width: 18.5rem;
}
[data-testid="stSidebar"] * { color: #E2E8F0; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #94A3B8; }
[data-testid="stSidebar"] > div:first-child {
    width: 100%;
    max-width: 18rem;
    padding: 1rem 1.1rem 1.25rem;
}
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 0.48rem;
    margin-top: .35rem;
}
.nav-heading {
    margin: .15rem 0 .25rem;
    padding: 0 .25rem;
    color: #BAE6FD !important;
    font-size: .68rem;
    font-weight: 800;
    letter-spacing: .16em;
    text-transform: uppercase;
}

.brand { display:flex; align-items:center; gap:.7rem; padding:.35rem 0 1.35rem 0; }
.brand-logo {
    width:44px; height:44px; border-radius:12px; display:flex;
    align-items:center; justify-content:center; font-size:1.4rem;
    background: linear-gradient(135deg, var(--blue), var(--teal));
    box-shadow: 0 6px 16px rgba(14,165,164,.4);
}
.brand-name { font-size:1.3rem; font-weight:800; letter-spacing:.08em; color:#fff !important; line-height:1.1; }
.brand-sub { font-size:.72rem; color:#94A3B8 !important; letter-spacing:.04em; }
[data-testid="stSidebar"] .stButton {
    width: 100%;
    margin: 0.12rem 0;
}
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    min-height: 48px;
    justify-content: flex-start;
    text-align: left;
    border: 1px solid rgba(255,255,255,.11);
    border-radius: 10px;
    padding: 0.78rem 0.95rem;
    background: rgba(255,255,255,.075);
    color: #FFFFFF !important;
    font-size: .94rem;
    font-weight: 700;
    box-shadow: none;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255,255,255,.14);
    border-color: #93C5FD;
    transform: translateX(3px);
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #2563EB, #0E7490);
    border-color: #93C5FD;
    box-shadow: 0 8px 20px rgba(37,99,235,.42);
}
[data-testid="stSidebar"] .stButton > button p {
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] .stButton > button * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF;
}
.side-foot {
    margin-top: 1.5rem; padding: .85rem 1rem; border-radius: 12px; font-size: .75rem;
    background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.08);
    color: #94A3B8 !important; line-height: 1.5;
}

/* ---------- Hero ---------- */
.hero {
    position: relative; overflow: hidden; border-radius: 22px;
    padding: 2.6rem 2.8rem; margin-bottom: 1.6rem; color: #fff;
    background:
        radial-gradient(circle at 85% 20%, rgba(14,165,164,.55), transparent 45%),
        radial-gradient(circle at 10% 110%, rgba(37,99,235,.55), transparent 50%),
        linear-gradient(135deg, #0B1F3A 0%, #12305A 100%);
    box-shadow: 0 18px 40px rgba(11,31,58,.25);
}
.hero .eyebrow {
    display:inline-block; font-size:.72rem; font-weight:700; letter-spacing:.14em;
    text-transform:uppercase; padding:.3rem .75rem; border-radius:999px;
    background: rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.18);
    color:#CFE8FF !important; margin-bottom:1rem;
}
.hero h1 { color:#fff !important; font-size:2.7rem; font-weight:800; margin:0 0 .35rem 0; padding:0; }
.hero h2 { color:#BFDBFE !important; font-size:1.15rem; font-weight:500; margin:0 0 .9rem 0; padding:0; }
.hero p  { color:#DBEAFE !important; font-size:1rem; margin:0; max-width:640px; }

.page-head { margin-bottom: 1.3rem; }
.page-head .kicker {
    font-size:.72rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase;
    color: var(--blue) !important;
}
.page-head h1 { font-size:2rem; font-weight:800; margin:.15rem 0 .3rem 0; padding:0; }
.page-head p { color: var(--muted) !important; margin:0; font-size:1rem; }

/* ---------- Cards ---------- */
.kpi {
    background: var(--card); border:1px solid var(--line); border-radius:16px;
    padding:1.1rem 1.2rem; box-shadow: 0 2px 8px rgba(15,23,42,.04);
    border-top: 4px solid var(--blue); height: 100%;
}
.kpi .k-label { font-size:.72rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; color:var(--muted) !important; }
.kpi .k-value { font-size:1.9rem; font-weight:800; color:var(--ink) !important; margin-top:.25rem; }
.kpi.teal  { border-top-color: var(--teal); }
.kpi.amber { border-top-color: #F59E0B; }
.kpi.violet{ border-top-color: #7C3AED; }
.kpi.rose  { border-top-color: #E11D48; }

.feature {
    background: var(--card); border:1px solid var(--line); border-radius:16px;
    padding:1.4rem; height:100%; box-shadow: 0 2px 8px rgba(15,23,42,.04);
    transition: transform .15s ease, box-shadow .15s ease;
}
.feature:hover { transform: translateY(-3px); box-shadow: 0 12px 24px rgba(15,23,42,.08); }
.feature .f-icon {
    width:44px; height:44px; border-radius:12px; display:flex; align-items:center;
    justify-content:center; font-size:1.3rem; margin-bottom:.8rem;
    background: linear-gradient(135deg, #DBEAFE, #CCFBF1);
}
.feature h4 { margin:0 0 .35rem 0; font-size:1.02rem; font-weight:700; }
.feature p  { margin:0; font-size:.9rem; color:var(--muted) !important; line-height:1.55; }

.section-title { display:flex; align-items:center; gap:.6rem; margin: .4rem 0 .2rem 0; }
.section-title .s-icon {
    width:32px; height:32px; border-radius:9px; display:flex; align-items:center;
    justify-content:center; background:#E0EAFF; font-size:1rem;
}
.section-title .s-text { font-size:1.08rem; font-weight:700; color:var(--ink) !important; }
.section-sub { color:var(--muted) !important; font-size:.86rem; margin:0 0 .6rem 2.6rem; }

.pill {
    display:inline-block; padding:.4rem .9rem; margin:.25rem .3rem .25rem 0;
    border-radius:999px; font-size:.82rem; font-weight:600;
    background:#EEF2FF; color:#3730A3 !important; border:1px solid #E0E7FF;
}

.note {
    border-radius:14px; padding:1rem 1.2rem; font-size:.92rem; line-height:1.55;
    border:1px solid; margin: .6rem 0 1rem 0;
}
.note.info { background:#EFF6FF; border-color:#BFDBFE; color:#1E3A8A !important; }
.note.warn { background:#FFFBEB; border-color:#FDE68A; color:#78350F !important; }
.note b { color: inherit !important; }

/* ---------- Prediction result ---------- */
.risk-card {
    border-radius:20px; padding:1.8rem 2rem; margin-top:.5rem; border:1px solid;
    box-shadow: 0 12px 30px rgba(15,23,42,.08);
}
.risk-card.late { background: linear-gradient(135deg, #FEF2F2, #FFFFFF); border-color:#FECACA; }
.risk-card.ok   { background: linear-gradient(135deg, #ECFDF5, #FFFFFF); border-color:#A7F3D0; }
.risk-top { display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:1rem; }
.risk-label { font-size:.75rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; color:var(--muted) !important; }
.risk-score { font-size:3.4rem; font-weight:800; line-height:1.1; color:var(--ink) !important; }
.badge { padding:.5rem 1.1rem; border-radius:999px; font-weight:700; font-size:.9rem; }
.badge.late { background:var(--danger); color:#fff !important; }
.badge.ok   { background:var(--ok); color:#fff !important; }
.risk-bar {
    position:relative; height:14px; border-radius:999px; margin-top:1.6rem;
    background: linear-gradient(90deg, #10B981 0%, #FACC15 30%, #F97316 60%, #DC2626 100%);
}
.risk-marker {
    position:absolute; top:-6px; width:6px; height:26px; border-radius:4px;
    background: var(--ink); transform: translateX(-50%);
    box-shadow: 0 0 0 3px rgba(255,255,255,.9);
}
.risk-threshold {
    position:absolute; top:-4px; bottom:-4px; width:0; border-left:2px dashed #475569;
}
.risk-scale { position:relative; height:1.4rem; margin-top:.55rem; font-size:.75rem; color:var(--muted) !important; }
.risk-scale span { position:absolute; transform: translateX(-50%); white-space:nowrap; }

/* ---------- Streamlit widgets ---------- */
[data-testid="stMetric"] {
    background: var(--card); border:1px solid var(--line); border-radius:14px;
    padding: 1rem 1.1rem; box-shadow: 0 2px 8px rgba(15,23,42,.04);
}
[data-testid="stMetricLabel"] p { color: var(--muted) !important; font-weight:600; }
[data-testid="stMetricValue"] { color: var(--ink) !important; font-weight:800; }

[data-testid="stForm"], div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"] .section-title) {
    background: var(--card);
}
[data-testid="stForm"] { border:1px solid var(--line); border-radius:18px; padding:1.4rem 1.6rem; box-shadow: 0 4px 14px rgba(15,23,42,.05); }

div[data-baseweb="select"] > div, .stNumberInput input, .stDateInput input {
    border-radius: 10px !important; background: #F8FAFC !important; border-color: var(--line) !important;
}

.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
    border-radius: 12px; font-weight: 700; padding: .7rem 1.4rem; border: none;
    background: linear-gradient(90deg, var(--blue), var(--teal)); color:#fff !important;
    box-shadow: 0 8px 18px rgba(37,99,235,.28); transition: all .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-2px); box-shadow: 0 12px 24px rgba(37,99,235,.38); color:#fff !important;
}
.stButton > button p, .stDownloadButton > button p, [data-testid="stFormSubmitButton"] > button p { color:#fff !important; }

[data-testid="stFileUploader"] section {
    background: #fff; border:2px dashed #93C5FD; border-radius:16px;
}
[data-testid="stFileUploader"] button { background: var(--blue); color:#fff; box-shadow:none; }

.stTabs [data-baseweb="tab-list"] { gap:.4rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] {
    height:46px; padding:0 1.2rem; border-radius:10px 10px 0 0; font-weight:600; color:var(--muted);
}
.stTabs [aria-selected="true"] { color: var(--blue) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--blue); height:3px; }

[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
[data-testid="stExpander"] { background:#fff; border:1px solid var(--line); border-radius:14px; }
hr { border-color: var(--line); }

/* ---------- Small screens ---------- */
@media (max-width: 768px) {
    .block-container { padding: 1.1rem 1rem 2rem; }
    .hero { padding: 1.7rem 1.35rem; border-radius: 16px; }
    .hero h1 { font-size: 2.15rem; }
    .hero h2 { font-size: 1rem; }
    .page-head h1 { font-size: 1.65rem; }
    .kpi { padding: .9rem; }
    .kpi .k-value { font-size: 1.5rem; }
    .feature { padding: 1.1rem; }
    .risk-card { padding: 1.25rem; }
    .risk-score { font-size: 2.5rem; }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================
# UI HELPERS
# ============================================================

def html(markup: str) -> None:
    """Render an HTML snippet (dedented, so Markdown never treats it as code)."""
    cleaned = "\n".join(
        line.strip() for line in textwrap.dedent(markup).strip().splitlines()
        if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


def stretch() -> dict:
    """Full-width kwargs that work on both old and new Streamlit versions."""
    try:
        from packaging.version import Version
        if Version(st.__version__) >= Version("1.50.0"):
            return {"width": "stretch"}
    except Exception:
        pass
    return {"use_container_width": True}


def page_header(kicker: str, title: str, subtitle: str) -> None:
    html(f"""
        <div class="page-head">
        <div class="kicker">{kicker}</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
        </div>
    """)


def section_title(icon: str, title: str, subtitle: str = "") -> None:
    html(f"""
        <div class="section-title"><div class="s-icon">{icon}</div>
        <div class="s-text">{title}</div></div>
    """)
    if subtitle:
        html(f'<div class="section-sub">{subtitle}</div>')


def note(kind: str, text: str) -> None:
    icon = "ℹ️" if kind == "info" else "⚠️"
    html(f'<div class="note {kind}">{icon}&nbsp; {text}</div>')


def kpi_card(label: str, value: str, tone: str = "") -> str:
    return (
        f'<div class="kpi {tone}"><div class="k-label">{label}</div>'
        f'<div class="k-value">{value}</div></div>'
    )


def risk_result_card(score: float, prediction: str) -> None:
    is_late = prediction == "Late"
    tone = "late" if is_late else "ok"
    label = "Late Delivery" if is_late else "Non-Late"
    pct = max(0.0, min(float(score), 1.0)) * 100
    threshold_pct = CLASSIFICATION_THRESHOLD * 100

    html(f"""
        <div class="risk-card {tone}">
        <div class="risk-top">
        <div>
        <div class="risk-label">Model Late-Delivery Score</div>
        <div class="risk-score">{score:.2%}</div>
        </div>
        <div><span class="badge {tone}">Predicted Status: {label}</span></div>
        </div>
        <div class="risk-bar">
        <div class="risk-threshold" style="left:{threshold_pct}%"></div>
        <div class="risk-marker" style="left:{pct}%"></div>
        </div>
        <div class="risk-scale">
        <span style="left:0%; transform:none;">0%</span>
        <span style="left:{threshold_pct}%">Threshold {threshold_pct:.0f}%</span>
        <span style="left:100%; transform:translateX(-100%);">100%</span>
        </div>
        </div>
    """)


def show_dataframe(df: pd.DataFrame) -> None:
    st.dataframe(df, **stretch())


# ============================================================
# SHARED MODEL CATEGORY LOADER
# ============================================================

@st.cache_resource
def get_model_and_categories():
    """
    Load the trained model once and retrieve the categories
    used by its fitted OneHotEncoder.
    """
    model = load_model()
    preprocessor = model.named_steps["preprocessor"]

    categorical_columns = next(
        columns
        for name, transformer, columns in preprocessor.transformers_
        if name == "cat"
    )

    encoder = preprocessor.named_transformers_["cat"]

    category_options = {
        column: sorted(categories.tolist())
        for column, categories in zip(
            categorical_columns,
            encoder.categories_
        )
    }

    return model, category_options


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    html("""
        <div class="brand">
        <div class="brand-logo">📦</div>
        <div>
        <div class="brand-name">NEXUS</div>
        <div class="brand-sub">SUPPLY CHAIN INTELLIGENCE</div>
        </div>
        </div>
        <div class="nav-heading">Main navigation</div>
    """)

    if "page" not in st.session_state:
        st.session_state.page = "Overview"

    for page_key, page_label in NAV_ITEMS.items():
        is_active = st.session_state.page == page_key
        if st.button(
            page_label,
            key=f"nav_{page_key}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state.page = page_key
            st.rerun()

    page = st.session_state.page

    html("""
        <div class="side-foot">
        <b>Experimental portfolio model</b><br>
        Trained on the DataCo supply chain dataset. Not for production decisions.
        </div>
    """)


# ============================================================
# OVERVIEW PAGE
# ============================================================

if page == "Overview":

    html("""
        <div class="hero">
        <span class="eyebrow">Supply Chain Intelligence Platform</span>
        <h1>NEXUS</h1>
        <h2>Connecting data. Predicting risks. Enabling smarter decisions.</h2>
        <p>NEXUS uses machine learning to analyse supply chain orders
        and predict late-delivery risks before they happen.</p>
        </div>
    """)

    section_title("📈", "Model Performance", "Final test-set results of the XGBoost classifier")

    cols = st.columns(5)
    kpis = [
        ("Accuracy", "60.13%", ""),
        ("Precision", "59.08%", "teal"),
        ("Recall", "99.53%", "amber"),
        ("F1 Score", "74.15%", "violet"),
        ("ROC-AUC", "77.83%", "rose"),
    ]
    for col, (label, value, tone) in zip(cols, kpis):
        col.markdown(kpi_card(label, value, tone), unsafe_allow_html=True)

    st.write("")
    section_title("🧭", "What You Can Do")

    f1, f2, f3 = st.columns(3)
    f1.markdown("""
        <div class="feature"><div class="f-icon">🎯</div>
        <h4>Single Order Prediction</h4>
        <p>Enter one order's details and get an instant late-delivery
        risk score with a clear Late / Non-Late status.</p></div>
    """, unsafe_allow_html=True)
    f2.markdown("""
        <div class="feature"><div class="f-icon">📂</div>
        <h4>Batch Scoring</h4>
        <p>Upload a CSV of orders, score them all at once and
        download the results for further analysis.</p></div>
    """, unsafe_allow_html=True)
    f3.markdown("""
        <div class="feature"><div class="f-icon">🔍</div>
        <h4>Model Explainability</h4>
        <p>Review evaluation metrics, the confusion matrix and SHAP
        feature importance to understand model behaviour.</p></div>
    """, unsafe_allow_html=True)

    st.write("")
    section_title("🛠️", "Project Technology Stack")

    stack = [
        "Python", "PostgreSQL", "SQL", "Power BI", "Pandas",
        "Scikit-learn", "XGBoost", "SHAP", "Streamlit",
    ]
    html("<div>" + "".join(f'<span class="pill">{t}</span>' for t in stack) + "</div>")

    note(
        "info",
        "<b>Note:</b> The model prioritizes late-delivery recall but "
        "generates many false positives. It is an experimental portfolio model.",
    )


# ============================================================
# SINGLE ORDER PREDICTION PAGE
# ============================================================

elif page == "Late Delivery Prediction":

    page_header(
        "Single Order",
        "Late Delivery Prediction",
        "Enter order information to estimate the model's late-delivery risk score.",
    )

    note(
        "warn",
        "Predictions are based on patterns in the DataCo dataset. "
        "This is an experimental portfolio model, not a "
        "production-ready delivery guarantee.",
    )

    try:
        model, category_options = get_model_and_categories()

        # Retrieve categories directly from the fitted model.
        market_options = category_options["market"]
        region_options = category_options["order_region"]
        country_options = category_options["order_country"]
        segment_options = category_options["customer_segment"]

        with st.form("prediction_form"):

            st.caption(
                "Use the order's scheduled shipping time and checkout details. "
                "The weekday is calculated from the selected order date."
            )

            # ------------------------------------------------
            # SHIPPING INFORMATION
            # ------------------------------------------------

            section_title("🚚", "Shipping Information", "Where and how the order ships")

            col1, col2 = st.columns(2)

            with col1:

                scheduled_shipping_days = st.selectbox(
                    "Scheduled Shipping Days",
                    [0, 1, 2, 4],
                    index=3,
                    help="Number of days promised for shipping at checkout.",
                )

                default_market_index = (
                    market_options.index("LATAM")
                    if "LATAM" in market_options
                    else 0
                )

                market = st.selectbox(
                    "Market",
                    market_options,
                    index=default_market_index
                )

            with col2:

                default_region_index = (
                    region_options.index("Central America")
                    if "Central America" in region_options
                    else 0
                )

                order_region = st.selectbox(
                    "Order Region",
                    region_options,
                    index=default_region_index
                )

                default_country_index = (
                    country_options.index("Estados Unidos")
                    if "Estados Unidos" in country_options
                    else 0
                )

                order_country = st.selectbox(
                    "Order Country",
                    country_options,
                    index=default_country_index
                )

            st.divider()

            # ------------------------------------------------
            # CUSTOMER INFORMATION
            # ------------------------------------------------

            section_title("👤", "Customer Information")

            default_segment_index = (
                segment_options.index("Consumer")
                if "Consumer" in segment_options
                else 0
            )

            customer_segment = st.selectbox(
                "Customer Segment",
                segment_options,
                index=default_segment_index
            )

            st.divider()

            # ------------------------------------------------
            # ORDER DETAILS
            # ------------------------------------------------

            section_title("🧾", "Order Details", "Basket size and financial values")

            col3, col4 = st.columns(2)

            with col3:

                total_items = st.number_input(
                    "Total Items",
                    min_value=1,
                    max_value=5,
                    value=2,
                    step=1
                )

                total_quantity = st.number_input(
                    "Total Quantity",
                    min_value=1,
                    max_value=24,
                    value=3,
                    step=1
                )

                distinct_categories = st.number_input(
                    "Distinct Categories",
                    min_value=1,
                    max_value=5,
                    value=2,
                    step=1
                )

                distinct_departments = st.number_input(
                    "Distinct Departments",
                    min_value=1,
                    max_value=5,
                    value=2,
                    step=1
                )

                distinct_products = st.number_input(
                    "Distinct Products",
                    min_value=1,
                    max_value=5,
                    value=2,
                    step=1
                )

            with col4:

                total_sales = st.number_input(
                    "Total Sales",
                    min_value=0.0,
                    value=500.0,
                    step=10.0,
                    help="Order sales amount in the dataset's currency.",
                )

                total_revenue = st.number_input(
                    "Total Revenue",
                    min_value=0.0,
                    value=450.0,
                    step=10.0,
                    help="Revenue amount recorded for this order.",
                )

                total_discount = st.number_input(
                    "Total Discount",
                    min_value=0.0,
                    value=50.0,
                    step=5.0
                )

                average_product_price = st.number_input(
                    "Average Product Price",
                    min_value=0.0,
                    value=150.0,
                    step=10.0
                )

            st.divider()

            # ------------------------------------------------
            # ORDER DATE AND TIME
            # ------------------------------------------------

            section_title("🗓️", "Order Date and Time")

            col5, col6 = st.columns(2)

            with col5:

                selected_order_date = st.date_input(
                    "Order Date",
                    value=date(2017, 6, 15),
                    min_value=date(2015, 1, 1),
                    max_value=date(2018, 1, 31),
                    format="YYYY-MM-DD"
                )

            with col6:

                order_hour = st.selectbox(
                    "Order Hour",
                    list(range(24)),
                    index=11
                )

            # Derive date features from the selected date.
            order_year = selected_order_date.year
            order_month = selected_order_date.month
            order_day = selected_order_date.day
            order_day_of_week = selected_order_date.weekday()

            st.caption(
                "Day of week: "
                f"{selected_order_date.strftime('%A')} "
                "(calculated automatically)"
            )

            st.write("")

            submitted = st.form_submit_button(
                "🔮  Predict Delivery Risk",
                **stretch()
            )

        # ----------------------------------------------------
        # PREDICTION PROCESSING
        # ----------------------------------------------------

        if submitted:

            input_data = pd.DataFrame([{
                "scheduled_shipping_days": scheduled_shipping_days,
                "market": market,
                "order_region": order_region,
                "order_country": order_country,
                "customer_segment": customer_segment,
                "total_items": total_items,
                "total_quantity": total_quantity,
                "distinct_categories": distinct_categories,
                "distinct_departments": distinct_departments,
                "distinct_products": distinct_products,
                "total_sales": total_sales,
                "total_revenue": total_revenue,
                "total_discount": total_discount,
                "average_product_price": average_product_price,
                "order_year": order_year,
                "order_month": order_month,
                "order_day": order_day,
                "order_day_of_week": order_day_of_week,
                "order_hour": order_hour
            }])

            result = predict_late_delivery(input_data)

            score = result[
                "Late_Delivery_Probability"
            ].iloc[0]

            prediction = result[
                "Predicted_Status"
            ].iloc[0]

            st.write("")
            section_title("🎯", "Prediction Result")

            risk_result_card(score, prediction)

            st.caption(
                "Classification threshold: 30%. This score is not "
                "a calibrated real-world probability. The selected "
                "threshold produces many false positives."
            )

            with st.expander("View submitted order information"):
                summary = input_data.T.reset_index()
                summary.columns = ["Feature", "Value"]
                summary["Value"] = summary["Value"].astype(str)
                show_dataframe(summary)

    except Exception as error:
        st.error(f"Unable to load or run the prediction page: {error}")


# ============================================================
# BATCH PREDICTION PAGE
# ============================================================

elif page == "Batch Prediction":

    page_header(
        "Bulk Scoring",
        "Batch Delivery Prediction",
        "Upload a CSV file containing order information to predict "
        "late-delivery risks for multiple orders.",
    )

    note(
        "warn",
        "The uploaded CSV must contain the same 19 input features "
        "used to train the model. Do not include target or "
        "post-delivery outcome columns as model inputs.",
    )

    left, right = st.columns([3, 1])

    with left:
        section_title("⬆️", "Upload Order Data")

    with right:
        template_csv = pd.DataFrame(
            [SAMPLE_ROW], columns=FEATURE_COLUMNS
        ).to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📄  Download CSV Template",
            data=template_csv,
            file_name="nexus_input_template.csv",
            mime="text/csv",
            **stretch()
        )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            batch_data = pd.read_csv(uploaded_file)

            if batch_data.empty:
                st.warning(
                    "This CSV has a header but no order rows. Add at least one "
                    "order and upload it again."
                )
                st.stop()

            missing_columns = [
                column for column in FEATURE_COLUMNS
                if column not in batch_data.columns
            ]
            extra_columns = [
                column for column in batch_data.columns
                if column not in FEATURE_COLUMNS
            ]
            missing_values = (
                batch_data[FEATURE_COLUMNS].isna().sum()
                if not missing_columns
                else pd.Series(dtype="int64")
            )
            columns_with_missing_values = missing_values[missing_values > 0]

            if missing_columns:
                st.error(
                    "Some required model inputs are missing. Add these exact "
                    "column names to your CSV:"
                )
                st.code(", ".join(missing_columns), language=None)
            elif columns_with_missing_values.any():
                st.warning("Some order rows have blank values. Fill in all required fields before predicting.")
                st.dataframe(columns_with_missing_values.rename("Blank cells").to_frame(), **stretch())
            else:
                order_label = "order" if len(batch_data) == 1 else "orders"
                st.success(
                    f"CSV ready: {len(batch_data):,} {order_label} with all "
                    "required fields."
                )

            if extra_columns:
                st.info(
                    "Additional columns will be kept in the downloaded results, "
                    "but only the 19 model input fields are used for prediction."
                )

            section_title("👁️", "Uploaded Data Preview", "First 10 rows")

            show_dataframe(batch_data.head(10))

            st.write(f"Total Orders: {len(batch_data):,}")

            if st.button(
                "⚡  Predict All Orders",
                disabled=bool(missing_columns) or bool(columns_with_missing_values.any()),
                **stretch()
            ):

                predictions = predict_late_delivery(batch_data)

                results = pd.concat(
                    [
                        batch_data.reset_index(drop=True),
                        predictions.reset_index(drop=True)
                    ],
                    axis=1
                )

                # Keep results across reruns (e.g. after clicking download).
                st.session_state["batch_results"] = results
                st.session_state["batch_source"] = uploaded_file.name

            if (
                "batch_results" in st.session_state
                and st.session_state.get("batch_source") == uploaded_file.name
            ):
                results = st.session_state["batch_results"]

                st.success("Predictions completed successfully!")

                st.write("")
                section_title("📊", "Prediction Summary")

                total_orders = len(results)

                late_orders = (
                    results["Predicted_Status"] == "Late"
                ).sum()

                non_late_orders = total_orders - late_orders

                late_share = late_orders / total_orders if total_orders else 0

                col1, col2, col3, col4 = st.columns(4)

                col1.metric("Total Orders", f"{total_orders:,}")
                col2.metric("Predicted Late", f"{late_orders:,}")
                col3.metric("Predicted Non-Late", f"{non_late_orders:,}")
                col4.metric("Predicted Late Share", f"{late_share:.1%}")

                st.write("")
                section_title("🗂️", "Prediction Results")

                show_dataframe(results)

                csv_data = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="⬇️  Download Prediction Results",
                    data=csv_data,
                    file_name="nexus_batch_predictions.csv",
                    mime="text/csv",
                    **stretch()
                )

        except Exception as error:
            st.error(f"Unable to process CSV file: {error}")


# ============================================================
# MODEL INSIGHTS PAGE
# ============================================================

elif page == "Model Insights":

    page_header(
        "Explainability",
        "Model Insights",
        "Explore the performance, prediction behaviour "
        "and explainability of the NEXUS XGBoost model.",
    )

    REPORTS_DIR = PROJECT_ROOT / "reports"

    tab_perf, tab_shap, tab_limits = st.tabs(
        ["📈  Performance", "🧠  Explainability", "⚠️  Limitations"]
    )

    # --------------------------------------------------------
    # MODEL PERFORMANCE + CONFUSION MATRIX
    # --------------------------------------------------------

    with tab_perf:

        section_title("🏁", "Model Evaluation Metrics")

        metrics_path = REPORTS_DIR / "model_evaluation_metrics.csv"

        if metrics_path.exists():

            metrics_df = pd.read_csv(metrics_path)

            col1, col2, col3, col4, col5 = st.columns(5)
            metric_columns = [col1, col2, col3, col4, col5]
            tones = ["", "teal", "amber", "violet", "rose"]

            for column, tone, (_, row) in zip(
                metric_columns,
                tones,
                metrics_df.iterrows()
            ):
                column.markdown(
                    kpi_card(str(row["Metric"]), f"{row['Score']:.2%}", tone),
                    unsafe_allow_html=True,
                )

        else:
            st.warning(
                f"Model evaluation report not found: {metrics_path}"
            )

        st.write("")
        section_title("🧮", "Confusion Matrix")

        confusion_path = REPORTS_DIR / "confusion_matrix.csv"

        if confusion_path.exists():

            confusion_df = pd.read_csv(
                confusion_path,
                index_col=0
            )

            show_dataframe(confusion_df)

            st.caption(
                "The matrix shows correct predictions and "
                "false alarms for the final test dataset."
            )

        else:
            st.warning(
                f"Confusion matrix report not found: {confusion_path}"
            )

    # --------------------------------------------------------
    # SHAP FEATURE IMPORTANCE
    # --------------------------------------------------------

    with tab_shap:

        section_title("🧠", "SHAP Feature Importance", "Top 15 features by mean absolute SHAP value")

        shap_path = REPORTS_DIR / "shap_feature_importance.csv"

        if shap_path.exists():

            shap_df = pd.read_csv(shap_path)

            shap_df["Feature"] = (
                shap_df["Feature"]
                .astype(str)
                .str.replace("num__", "", regex=False)
                .str.replace("cat__", "", regex=False)
            )

            top_features = (
                shap_df.head(15)
                .sort_values(
                    "Mean_SHAP_Importance",
                    ascending=True
                )
            )

            st.bar_chart(
                top_features.set_index("Feature")[
                    "Mean_SHAP_Importance"
                ],
                horizontal=True,
                color="#2563EB",
            )

            st.caption(
                "Mean absolute SHAP values show how strongly "
                "features contribute to model predictions on "
                "the validation sample. They do not indicate causation."
            )

        else:
            st.warning(
                f"SHAP feature importance report not found: {shap_path}"
            )

    # --------------------------------------------------------
    # MODEL LIMITATIONS
    # --------------------------------------------------------

    with tab_limits:

        section_title("⚠️", "Model Limitations")

        note(
            "warn",
            """
            <ul style="margin:0; padding-left:1.2rem;">
            <li>The model was trained using the DataCo supply chain dataset.</li>
            <li>Final test accuracy is approximately 60.13%.</li>
            <li>The selected 0.30 threshold produces many false positives.</li>
            <li>The model's scores are not calibrated probabilities.</li>
            <li>Scheduled shipping days dominate model explanations.</li>
            <li>Results should not be treated as production-ready decisions.</li>
            </ul>
            """,
        )
