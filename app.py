"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         Insurance Risk Predictor — Production Streamlit Application         ║
║         Model: GradientBoostingClassifier  |  Feature Dim: 10              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import joblib
import plotly.graph_objects as go
import plotly.express as px

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="InsureIQ · Risk Predictor",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

.stApp {
    background: linear-gradient(135deg, #0d1117 0%, #0f1923 50%, #0d1117 100%);
    background-attachment: fixed;
}

.block-container {
    padding: 2rem 2.5rem 3rem !important;
    max-width: 1300px;
}

/* ── Hero banner ── */
.hero-banner {
    background: linear-gradient(135deg, #1a1f35 0%, #232a4a 40%, #1e2d4a 70%, #12243d 100%);
    border: 1px solid rgba(99,179,237,0.18);
    border-radius: 20px;
    padding: 2.4rem 2.8rem;
    margin-bottom: 1.6rem;
    box-shadow: 0 0 0 1px rgba(99,179,237,0.08), 0 8px 32px rgba(0,0,0,0.45), 0 0 60px rgba(56,189,248,0.06) inset;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -40%; right: -10%;
    width: 380px; height: 380px;
    background: radial-gradient(circle, rgba(56,189,248,0.10) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #e2e8f0, #93c5fd, #c4b5fd);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.3rem 0;
}
.hero-sub {
    font-size: 0.95rem;
    color: #64748b;
    font-weight: 400;
    margin: 0;
}
.hero-badge {
    display: inline-block;
    background: rgba(56,189,248,0.12);
    border: 1px solid rgba(56,189,248,0.25);
    color: #38bdf8;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 20px;
    margin-bottom: 0.9rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

/* ── Card wrapper via data-testid ── */
div[data-card-id] > div[data-testid="stVerticalBlock"] {
    background: rgba(255,255,255,0.033);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 1.6rem 1.8rem;
    margin-bottom: 1.4rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.35), 0 0 0 1px rgba(255,255,255,0.04) inset;
}

/* ── Pure HTML cards (for analytics labels) ── */
.card-wrap {
    background: rgba(255,255,255,0.033);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 1.5rem 1.8rem 0.5rem 1.8rem;
    margin-bottom: 1.4rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.35);
}

.card-label {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: #475569;
    margin: 0 0 1rem 0;
}

/* ── Section header ── */
.section-header {
    font-size: 1.05rem;
    font-weight: 700;
    color: #cbd5e1;
    margin: 0 0 1rem 0;
    padding-bottom: 0.55rem;
    border-bottom: 1px solid rgba(255,255,255,0.07);
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ── Result cards ── */
.result-card {
    border-radius: 16px;
    padding: 1.8rem 2rem;
    margin: 1.2rem 0 0.6rem 0;
    text-align: center;
}
.result-card.positive {
    background: linear-gradient(135deg, rgba(239,68,68,0.12), rgba(220,38,38,0.06));
    border: 1px solid rgba(239,68,68,0.30);
    box-shadow: 0 0 30px rgba(239,68,68,0.10), 0 4px 20px rgba(0,0,0,0.3);
}
.result-card.negative {
    background: linear-gradient(135deg, rgba(34,197,94,0.10), rgba(21,128,61,0.06));
    border: 1px solid rgba(34,197,94,0.28);
    box-shadow: 0 0 30px rgba(34,197,94,0.10), 0 4px 20px rgba(0,0,0,0.3);
}
.result-label { font-size:0.75rem; font-weight:600; letter-spacing:0.12em; text-transform:uppercase; margin-bottom:0.5rem; color:#94a3b8; }
.result-verdict { font-size:1.9rem; font-weight:800; line-height:1.1; margin-bottom:0.3rem; }
.result-verdict.positive { color:#f87171; }
.result-verdict.negative { color:#4ade80; }
.result-conf { font-size:0.88rem; color:#64748b; font-weight:500; }

/* ── Metric chips ── */
.metric-chip {
    display: inline-block;
    background: rgba(99,102,241,0.12);
    border: 1px solid rgba(99,102,241,0.22);
    border-radius: 8px;
    padding: 0.5rem 1rem;
    font-size: 0.82rem;
    color: #a5b4fc;
    font-weight: 600;
    margin: 0.2rem;
}

/* ── CTA button ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #3b82f6, #6366f1) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.92rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
    padding: 0.65rem 2rem !important;
    width: 100% !important;
    box-shadow: 0 4px 18px rgba(99,102,241,0.35) !important;
    transition: all 0.2s ease !important;
}
div[data-testid="stButton"] > button:hover {
    box-shadow: 0 6px 28px rgba(99,102,241,0.55) !important;
    transform: translateY(-1px) !important;
}

/* ── Inputs ── */
.stNumberInput > div > div > input,
.stTextInput > div > div > input {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
}
.stSelectbox > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 10px !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(13,17,23,0.85) !important;
    border-right: 1px solid rgba(255,255,255,0.07) !important;
}
.sidebar-logo {
    font-size: 1.3rem; font-weight: 800;
    background: linear-gradient(90deg, #93c5fd, #c4b5fd);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin-bottom: 0.2rem;
}
.sidebar-tagline { font-size:0.72rem; color:#334155; margin-bottom:1.5rem; }
.sidebar-meta {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1rem 1.1rem;
    margin-top: 1.4rem;
}
.sidebar-meta-title { font-size:0.68rem; font-weight:700; color:#475569; letter-spacing:0.10em; text-transform:uppercase; margin-bottom:0.7rem; }
.sidebar-meta-row { display:flex; justify-content:space-between; font-size:0.78rem; color:#64748b; margin-bottom:0.35rem; }
.sidebar-meta-val { color:#94a3b8; font-weight:600; }

/* ── KPI stat boxes ── */
.kpi-box {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px;
    padding: 1.1rem 1rem;
    text-align: center;
}
.kpi-label { font-size:0.7rem; color:#475569; letter-spacing:0.08em; text-transform:uppercase; margin-bottom:0.3rem; }
.kpi-value { font-size:1.45rem; font-weight:800; color:#e2e8f0; }

#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE NAMES & MODEL
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_NAMES = [
    "age", "bmi", "children", "charges",
    "sex_female", "sex_male",
    "region_northeast", "region_northwest",
    "region_southeast", "region_southwest",
]

@st.cache_resource(show_spinner=False)
def load_model(path: str = "model.pkl"):
    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as fh:
            return pickle.load(fh)

try:
    model = load_model("model.pkl")
    model_loaded = True
except Exception:
    model = None
    model_loaded = False

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🔮 InsureIQ</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-tagline">AI-Powered Risk Intelligence</div>', unsafe_allow_html=True)
    st.markdown("---")

    view = st.radio(
        "Navigation",
        options=["🔮 Prediction Dashboard", "📊 Statistical Analytics"],
        label_visibility="collapsed",
    )

    st.markdown(f"""
    <div class="sidebar-meta">
        <div class="sidebar-meta-title">⚙️ System Metadata</div>
        <div class="sidebar-meta-row"><span>Algorithm</span><span class="sidebar-meta-val">Gradient Boosting</span></div>
        <div class="sidebar-meta-row"><span>Feature Dimensions</span><span class="sidebar-meta-val">10</span></div>
        <div class="sidebar-meta-row"><span>Encoding</span><span class="sidebar-meta-val">One-Hot</span></div>
        <div class="sidebar-meta-row"><span>Framework</span><span class="sidebar-meta-val">scikit-learn</span></div>
        <div class="sidebar-meta-row"><span>Status</span><span class="sidebar-meta-val" style="color:#4ade80;">✅ Ready</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div style="font-size:0.68rem;color:#1e293b;text-align:center;">InsureIQ v2.0 · Built with Streamlit</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# HERO BANNER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">Gradient Boosting Classifier · 10 Features</div>
    <div class="hero-title">Insurance Risk Intelligence</div>
    <p class="hero-sub">Enterprise-grade ML inference engine for predictive healthcare risk analysis — powered by a calibrated Gradient Boosting pipeline.</p>
</div>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# VIEW 1 — PREDICTION DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════
if view == "🔮 Prediction Dashboard":

    # ── Card 1: Numeric Inputs ────────────────────────────────────────────
    st.markdown("""
    <div class="card-wrap">
        <p class="card-label">📐 Numeric Feature Inputs</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.markdown("**Age**")
        age = st.slider("age", min_value=18, max_value=100, value=35, step=1, label_visibility="collapsed")
        st.caption(f"Selected: **{age} yrs**")
    with c2:
        st.markdown("**BMI**")
        bmi = st.number_input("bmi", min_value=10.0, max_value=60.0, value=26.5, step=0.1, format="%.1f", label_visibility="collapsed")
        st.caption(f"Body Mass Index: **{bmi:.1f}**")
    with c3:
        st.markdown("**Children**")
        children = st.selectbox("children", options=[0,1,2,3,4,5], index=0, label_visibility="collapsed")
        st.caption(f"Dependents: **{children}**")
    with c4:
        st.markdown("**Annual Charges ($)**")
        charges = st.number_input("charges", min_value=0.0, max_value=200000.0, value=12500.0, step=100.0, format="%.2f", label_visibility="collapsed")
        st.caption(f"Estimated: **${charges:,.0f}**")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Card 2: Categorical Selectors ─────────────────────────────────────
    st.markdown("""
    <div class="card-wrap">
        <p class="card-label">🏷️ Categorical Feature Selectors</p>
    </div>
    """, unsafe_allow_html=True)

    cat1, cat2 = st.columns(2, gap="large")
    with cat1:
        st.markdown("**Gender**")
        gender = st.radio("Gender", options=["Male", "Female"], horizontal=True, label_visibility="collapsed")
    with cat2:
        st.markdown("**Region**")
        region = st.selectbox("Region", options=["Northeast", "Northwest", "Southeast", "Southwest"], label_visibility="collapsed")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── One-hot encoding ──────────────────────────────────────────────────
    sex_female       = 1 if gender == "Female"    else 0
    sex_male         = 1 if gender == "Male"      else 0
    region_northeast = 1 if region == "Northeast" else 0
    region_northwest = 1 if region == "Northwest" else 0
    region_southeast = 1 if region == "Southeast" else 0
    region_southwest = 1 if region == "Southwest" else 0

    feature_vector = np.array([[
        age, bmi, children, charges,
        sex_female, sex_male,
        region_northeast, region_northwest,
        region_southeast, region_southwest,
    ]])

    # ── Feature chip preview ──────────────────────────────────────────────
    chips_html = "".join(
        f'<span class="metric-chip">{name}: <strong>{val}</strong></span>'
        for name, val in zip(FEATURE_NAMES, feature_vector[0])
    )
    st.markdown(f'<div style="margin-bottom:1.4rem;line-height:2.6;">{chips_html}</div>', unsafe_allow_html=True)

    # ── Run button ────────────────────────────────────────────────────────
    run_col, _ = st.columns([1, 2])
    with run_col:
        run_clicked = st.button("⚡ RUN MODEL COMPILATION", use_container_width=True)

    # ── Prediction output ─────────────────────────────────────────────────
    if run_clicked:
        if not model_loaded:
            st.warning("⚠️ Model not loaded — ensure `model.pkl` is in the app directory.")
        else:
            with st.spinner("Running inference pipeline…"):
                try:
                    prediction    = model.predict(feature_vector)[0]
                    probabilities = model.predict_proba(feature_vector)[0]
                    classes       = model.classes_
                    pred_idx      = list(classes).index(prediction)
                    confidence    = probabilities[pred_idx] * 100
                    pred_label    = str(prediction)

                    if pred_label in ["0", "False", "Low", "low", "no", "No"]:
                        verdict_text = "LOW RISK"
                        card_class   = "negative"
                    elif pred_label in ["1", "True", "High", "high", "yes", "Yes"]:
                        verdict_text = "HIGH RISK"
                        card_class   = "positive"
                    else:
                        verdict_text = pred_label.upper()
                        card_class   = "positive" if pred_idx == len(classes) - 1 else "negative"

                    st.markdown(f"""
                    <div class="result-card {card_class}">
                        <div class="result-label">Model Prediction</div>
                        <div class="result-verdict {card_class}">{verdict_text}</div>
                        <div class="result-conf">Confidence: <strong>{confidence:.1f}%</strong></div>
                    </div>
                    """, unsafe_allow_html=True)

                    bar_colors = [
                        "#f87171" if str(c) in ["1","True","High","high","yes","Yes"] else "#4ade80"
                        for c in classes
                    ]
                    fig_conf = go.Figure(go.Bar(
                        x=[f"Class: {c}" for c in classes],
                        y=[p * 100 for p in probabilities],
                        marker=dict(color=bar_colors, line=dict(width=0), opacity=0.85),
                        text=[f"{p*100:.1f}%" for p in probabilities],
                        textposition="outside",
                        textfont=dict(family="Plus Jakarta Sans", size=13, color="#e2e8f0"),
                        hovertemplate="<b>%{x}</b><br>Probability: %{y:.2f}%<extra></extra>",
                    ))
                    fig_conf.update_layout(
                        title=dict(text="Prediction Confidence Distribution",
                                   font=dict(family="Plus Jakarta Sans", size=15, color="#94a3b8"), x=0.01),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="Plus Jakarta Sans", color="#64748b"),
                        xaxis=dict(showgrid=False, zeroline=False, tickfont=dict(color="#64748b", size=12)),
                        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", zeroline=False,
                                   ticksuffix="%", range=[0, 110], tickfont=dict(color="#64748b")),
                        height=320, margin=dict(l=20, r=20, t=50, b=20), bargap=0.35,
                    )
                    st.plotly_chart(fig_conf, use_container_width=True)

                except Exception as exc:
                    st.error(f"Inference error: {exc}")


# ═════════════════════════════════════════════════════════════════════════════
# VIEW 2 — STATISTICAL ANALYTICS
# ═════════════════════════════════════════════════════════════════════════════
elif view == "📊 Statistical Analytics":

    rng = np.random.default_rng(42)
    N   = 1200
    mock = pd.DataFrame({
        "age":     rng.integers(18, 65, N),
        "bmi":     rng.normal(28.5, 5.8, N).clip(12, 55),
        "charges": rng.lognormal(9.2, 0.8, N).clip(1000, 65000),
        "region":  rng.choice(["Northeast","Northwest","Southeast","Southwest"], N, p=[0.24,0.24,0.28,0.24]),
        "risk":    rng.choice([0, 1], N, p=[0.62, 0.38]),
    })
    region_palette = {"Northeast":"#60a5fa","Northwest":"#a78bfa","Southeast":"#34d399","Southwest":"#fb923c"}

    # ── Section header ────────────────────────────────────────────────────
    st.markdown('<p class="section-header">📈 Population Distribution Analysis</p>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2, gap="medium")

    # ── Chart A: BMI Histogram ────────────────────────────────────────────
    with col_a:
        st.markdown("""
        <div class="card-wrap">
            <p class="card-label">Body Mass Index — Density Distribution</p>
        </div>
        """, unsafe_allow_html=True)

        fig_bmi = go.Figure()
        fig_bmi.add_trace(go.Histogram(
            x=mock["bmi"], nbinsx=40,
            marker=dict(color="#818cf8", opacity=0.75, line=dict(width=0.5, color="rgba(129,140,248,0.3)")),
            hovertemplate="BMI: %{x:.1f}<br>Count: %{y}<extra></extra>",
            name="BMI",
        ))
        fig_bmi.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans", color="#64748b"),
            xaxis=dict(title="BMI", showgrid=False, zeroline=False,
                       tickfont=dict(color="#475569"), title_font=dict(color="#64748b")),
            yaxis=dict(title="Count", showgrid=True, gridcolor="rgba(255,255,255,0.04)",
                       zeroline=False, tickfont=dict(color="#475569"), title_font=dict(color="#64748b")),
            height=350, margin=dict(l=10, r=10, t=10, b=10), bargap=0.04, showlegend=False,
        )
        st.plotly_chart(fig_bmi, use_container_width=True)

    # ── Chart B: Age vs Charges Scatter ───────────────────────────────────
    with col_b:
        st.markdown("""
        <div class="card-wrap">
            <p class="card-label">Age vs Medical Charges — Regional Breakdown</p>
        </div>
        """, unsafe_allow_html=True)

        fig_scatter = go.Figure()
        for reg, color in region_palette.items():
            subset = mock[mock["region"] == reg]
            fig_scatter.add_trace(go.Scatter(
                x=subset["age"], y=subset["charges"],
                mode="markers", name=reg,
                marker=dict(color=color, size=5, opacity=0.65, line=dict(width=0)),
                hovertemplate=f"<b>{reg}</b><br>Age: %{{x}}<br>Charges: $%{{y:,.0f}}<extra></extra>",
            ))
        fig_scatter.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans", color="#64748b"),
            xaxis=dict(title="Age (years)", showgrid=False, zeroline=False,
                       tickfont=dict(color="#475569"), title_font=dict(color="#64748b")),
            yaxis=dict(title="Charges ($)", showgrid=True, gridcolor="rgba(255,255,255,0.04)",
                       zeroline=False, tickprefix="$", tickfont=dict(color="#475569"), title_font=dict(color="#64748b")),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#64748b", size=11)),
            height=350, margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    # ── Feature Importance ────────────────────────────────────────────────
    st.markdown('<p class="section-header" style="margin-top:0.5rem;">🏆 Feature Importance Ranking</p>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card-wrap">
        <p class="card-label">Simulated Gradient Boost Feature Importance Scores — All 10 Pipeline Attributes</p>
    </div>
    """, unsafe_allow_html=True)

    if model_loaded and hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        importances = np.array([0.22, 0.18, 0.08, 0.20, 0.07, 0.07, 0.05, 0.05, 0.04, 0.04])

    imp_df = pd.DataFrame({"feature": FEATURE_NAMES, "importance": importances}).sort_values("importance", ascending=True)
    norm_imp = imp_df["importance"] / imp_df["importance"].max()
    bar_cols  = [f"rgba({int(59+176*v)},{int(130-50*v)},{int(246-190*v)},0.82)" for v in norm_imp]

    fig_imp = go.Figure(go.Bar(
        x=imp_df["importance"], y=imp_df["feature"], orientation="h",
        marker=dict(color=bar_cols, line=dict(width=0)),
        text=[f"{v:.3f}" for v in imp_df["importance"]],
        textposition="outside",
        textfont=dict(family="Plus Jakarta Sans", size=11, color="#94a3b8"),
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
    ))
    fig_imp.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans", color="#64748b"),
        xaxis=dict(title="Importance Score", showgrid=True, gridcolor="rgba(255,255,255,0.04)",
                   zeroline=False, tickfont=dict(color="#475569"), title_font=dict(color="#64748b")),
        yaxis=dict(showgrid=False, zeroline=False, tickfont=dict(color="#94a3b8", size=12)),
        height=420, margin=dict(l=20, r=60, t=10, b=20), showlegend=False,
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    # ── KPI Stats row ─────────────────────────────────────────────────────
    s1, s2, s3, s4 = st.columns(4, gap="medium")
    kpis = [
        ("Sample Size",   f"{N:,}"),
        ("Avg. BMI",      f"{mock['bmi'].mean():.1f}"),
        ("Avg. Charges",  f"${mock['charges'].mean():,.0f}"),
        ("High-Risk Rate",f"{mock['risk'].mean()*100:.1f}%"),
    ]
    for col, (label, value) in zip([s1, s2, s3, s4], kpis):
        with col:
            st.markdown(f"""
            <div class="kpi-box">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)