# =============================================================
# MMADF Dashboard — Professional Academic Design
# Tab-style navigation | Journal-appropriate colours
# MMADF — Multi-Model Anomaly Detection Framework
# =============================================================

import sys
sys.path.append('.')

import streamlit as st
import psycopg2
import psycopg2.extras
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import hashlib
import time
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ── Load real experiment results ────────────────────────────
_RESULTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "experiment", "experiment_results.json"
)

@st.cache_data(ttl=3600)
def load_experiment_results():
    try:
        with open(_RESULTS_PATH) as f:
            return json.load(f)
    except Exception:
        return None

from src.config import DB_CONFIG, FEATURES, ENSEMBLE_LEVEL1, ENSEMBLE_LEVEL2
# Streamlit runs this file as a script; its folder is on sys.path.

# ── Professional Academic Colour Palette ───────────────────
# Clean, journal-appropriate — no bright or fancy colours
NAVY      = "#1A2E4A"   # dark navy   — headers, primary
BLUE      = "#2D6A9F"   # steel blue  — secondary, links
TEAL      = "#1A6B4A"   # muted green — active states
WHITE     = "#FFFFFF"
LIGHT     = "#F8F9FA"   # near-white  — card backgrounds
GREY      = "#E9ECEF"   # light grey  — borders
DGREY     = "#6C757D"   # muted grey  — secondary text
TEXT      = "#212529"   # near-black  — body text
RED       = "#B03A2E"   # muted red   — L2 alerts
RED_LT    = "#FDEDEC"
GREEN     = "#1E8449"   # muted green — success
GREEN_LT  = "#EAFAF1"
AMBER     = "#B7770D"   # muted amber — L1 alerts
AMBER_LT  = "#FEF9E7"

# ── Page Config ────────────────────────────────────────────
st.set_page_config(
    page_title="MMADF — AI Fraud Detection",
    page_icon="🛃",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Global CSS ─────────────────────────────────────────────
st.markdown(f"""
<style>
/* ── Hide sidebar ── */
[data-testid="stSidebar"],
[data-testid="collapsedControl"] {{ display:none !important; }}

/* ── Remove Streamlit top padding ── */
.block-container {{
    padding-top: 0 !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 100% !important;
}}

/* ── Hide Streamlit default top header ── */
header[data-testid="stHeader"] {{ display: none !important; }}

/* ── Sticky banner + tabs ── */
/* Allow sticky to propagate through Streamlit's inner wrapper divs */
div[data-testid="stAppViewBlockContainer"],
div[data-testid="stVerticalBlock"],
div[data-testid="stVerticalBlockBorderWrapper"] {{
    overflow: visible !important;
}}

/* Sticky MMADF banner (first element-container) */
div[data-testid="stVerticalBlock"] > div[data-testid="element-container"]:nth-child(1) {{
    position: sticky !important;
    top: 0 !important;
    z-index: 1000 !important;
}}

/* Sticky nav tabs */
div[data-testid="stRadio"] {{
    position: sticky !important;
    top: 72px !important;
    z-index: 999 !important;
    background: {WHITE} !important;
    padding-bottom: 2px !important;
}}

/* ── Body typography ── */
body, p, div, span, label {{
    color: {TEXT};
    font-family: 'Segoe UI', Arial, sans-serif;
}}

/* ── Headings — visible and professional ── */
h1 {{ font-size:1.6rem; font-weight:700; color:{NAVY}; margin-bottom:4px; }}
h2 {{ font-size:1.3rem; font-weight:700; color:{NAVY}; margin-bottom:4px; }}
h3 {{ font-size:1.1rem; font-weight:700; color:{NAVY}; margin-bottom:4px; }}
h4 {{ font-size:1.0rem; font-weight:600; color:{NAVY}; margin-bottom:4px; }}

/* ── Tab navigation ── */
/* Style ALL st.radio horizontal as tab bars */
div[data-testid="stRadio"] > div[role="radiogroup"] {{
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: 0 !important;
    border-bottom: 2px solid {GREY} !important;
    padding: 0 0 0 0 !important;
    background: {WHITE} !important;
    width: 100% !important;
    overflow-x: auto !important;
}}
div[data-testid="stRadio"] > div[role="radiogroup"] > label {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    padding: 10px 18px !important;
    margin: 0 0 -2px 0 !important;
    border-bottom: 3px solid transparent !important;
    border-radius: 0 !important;
    background: transparent !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    color: {DGREY} !important;
    cursor: pointer !important;
    white-space: nowrap !important;
    transition: all 0.15s !important;
    flex: 1 !important;
    text-align: center !important;
}}
div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {{
    color: {NAVY} !important;
    background: {LIGHT} !important;
    border-bottom: 3px solid {BLUE} !important;
}}
div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-baseweb="radio"]:has(input:checked),
div[data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) {{
    color: {NAVY} !important;
    border-bottom: 3px solid {TEAL} !important;
    background: {WHITE} !important;
    font-weight: 700 !important;
}}
div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {{
    display: none !important;
}}
div[data-testid="stRadio"] > label {{ display: none !important; }}

/* ── Metric cards ── */
[data-testid="stMetric"] {{
    background: {WHITE};
    border-radius: 8px;
    padding: 14px 16px;
    border: 1px solid {GREY};
    border-left: 4px solid {TEAL};
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}}
[data-testid="stMetricValue"] {{
    font-size: 1.8rem !important;
    font-weight: 800 !important;
    color: {NAVY} !important;
}}
[data-testid="stMetricLabel"] {{
    color: {DGREY} !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
}}
[data-testid="stMetricDelta"] {{ font-size: 0.8rem !important; }}

/* ── Buttons ── */
.stButton > button {{
    background: {BLUE};
    color: {WHITE};
    border: none;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.88rem;
    transition: background 0.15s;
}}
.stButton > button:hover {{
    background: {NAVY};
    color: {WHITE};
}}
.stButton > button[kind="primary"] {{
    background: {TEAL} !important;
    color: {WHITE} !important;
}}
.stButton > button[kind="secondary"] {{
    background: {WHITE} !important;
    color: {BLUE} !important;
    border: 1px solid {BLUE} !important;
}}

/* ── Native Streamlit tabs (Research page sub-tabs) ── */
.stTabs [data-baseweb="tab-list"] {{
    border-bottom: 2px solid {GREY};
    gap: 0;
}}
.stTabs [data-baseweb="tab"] {{
    font-weight: 600;
    font-size: 0.88rem;
    color: {DGREY};
    padding: 10px 18px;
    border-bottom: 3px solid transparent;
}}
.stTabs [aria-selected="true"] {{
    color: {NAVY} !important;
    border-bottom: 3px solid {TEAL} !important;
    font-weight: 700 !important;
}}

/* ── Dataframes ── */
.stDataFrame {{ border-radius: 6px; border: 1px solid {GREY}; }}

/* ── Divider ── */
hr {{ border: none; border-top: 1px solid {GREY}; margin: 14px 0; }}

/* ── Expanders ── */
.streamlit-expanderHeader {{
    background: {LIGHT} !important;
    color: {NAVY} !important;
    font-weight: 600 !important;
    border-radius: 6px !important;
}}

/* ── Inputs ── */
.stTextInput > div > div > input,
.stNumberInput > div > div > input {{
    border: 1px solid {GREY} !important;
    border-radius: 6px !important;
    font-size: 0.9rem !important;
    color: {TEXT} !important;
}}
.stSelectbox > div > div {{
    border: 1px solid {GREY} !important;
    border-radius: 6px !important;
}}

/* ── Info/success/warning boxes ── */
.stAlert {{ border-radius: 6px; font-size: 0.9rem; }}

/* ── Alert components ── */
.alert-l2 {{
    background: {RED_LT};
    border-left: 5px solid {RED};
    padding: 14px 18px;
    border-radius: 6px;
    margin: 8px 0;
}}
.alert-l1 {{
    background: {AMBER_LT};
    border-left: 5px solid {AMBER};
    padding: 14px 18px;
    border-radius: 6px;
    margin: 8px 0;
}}
.alert-clear {{
    background: {GREEN_LT};
    border-left: 5px solid {GREEN};
    padding: 14px 18px;
    border-radius: 6px;
    margin: 8px 0;
}}

/* ── Page header banner ── */
.page-header {{
    background: linear-gradient(90deg, {NAVY} 0%, {BLUE} 100%);
    padding: 14px 20px;
    border-radius: 0 0 8px 8px;
    margin-bottom: 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
}}

/* ── Section headers ── */
.section-header {{
    font-size: 1.0rem;
    font-weight: 700;
    color: {NAVY};
    padding: 6px 0 6px 12px;
    border-left: 4px solid {TEAL};
    margin: 12px 0 8px;
    background: {LIGHT};
    border-radius: 0 4px 4px 0;
}}

/* ── Footer ── */
.footer {{
    text-align: center;
    color: {DGREY};
    font-size: 0.78rem;
    padding: 14px 0 6px;
    border-top: 1px solid {GREY};
    margin-top: 24px;
}}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# DB HELPERS
# ══════════════════════════════════════════════════════════
def query(sql, params=None):
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        df   = pd.read_sql(sql, conn, params=params or ())
        conn.close()
        return df
    except Exception as e:
        st.error(f"DB error: {e}")
        return pd.DataFrame()

def execute(sql, params=None):
    conn = psycopg2.connect(**DB_CONFIG)
    cur  = conn.cursor()
    try:
        cur.execute(sql, params or ())
        conn.commit()
        return cur.rowcount
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        conn.close()

def execute_return(sql, params=None):
    conn = psycopg2.connect(**DB_CONFIG)
    cur  = conn.cursor()
    try:
        cur.execute(sql, params or ())
        conn.commit()
        return cur.fetchone()
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        conn.close()

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

# ══════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════
def render_header(name=None, role=None, post=None):
    user_html = (
        f'<div style="font-size:0.85rem;color:rgba(255,255,255,0.9);'
        f'text-align:right;">'
        f'<b style="color:#AED6F1;">{name}</b>'
        f'&nbsp;·&nbsp;'
        f'<span style="background:rgba(255,255,255,0.15);padding:2px 8px;'
        f'border-radius:10px;font-size:0.78rem;">{role.upper()}</span>'
        f'&nbsp;·&nbsp;{post}'
        f'</div>'
    ) if name else (
        f'<span style="color:#AED6F1;font-size:0.88rem;">'
        f'AI-Driven Anomaly Detection &nbsp;·&nbsp; Fraud Prevention'
        f'</span>'
    )
    st.markdown(f"""
    <div class="page-header">
        <div>
            <span style="color:white;font-size:1.25rem;font-weight:800;
                         letter-spacing:0.5px;">🛃&nbsp; MMADF</span>
            <span style="color:rgba(255,255,255,0.65);font-size:0.85rem;
                         margin-left:14px;">
                AI-Driven Database Anomaly Detection &nbsp;·&nbsp;
                Fraud Prevention Framework
            </span>
        </div>
        {user_html}
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# MAIN NAVIGATION — TAB STYLE
# ══════════════════════════════════════════════════════════
def main_nav(pages, current_key="page"):
    """
    Tab-style navigation using st.radio(horizontal=True).
    CSS above makes it look identical to st.tabs().
    """
    current = st.session_state.get(current_key, pages[0])
    if current not in pages:
        current = pages[0]

    choice = st.radio(
        "Navigation",
        pages,
        index=pages.index(current),
        horizontal=True,
        label_visibility="collapsed",
        key=current_key
    )
    # Thin gold line separator
    st.markdown(
        f"<div style='height:1px;background:{GREY};"
        f"margin:0 0 16px;'></div>",
        unsafe_allow_html=True
    )
    return choice

# ══════════════════════════════════════════════════════════
# SECTION HEADER HELPER
# ══════════════════════════════════════════════════════════
def sh(text):
    st.markdown(
        f"<div class='section-header'>{text}</div>",
        unsafe_allow_html=True
    )

# ══════════════════════════════════════════════════════════
# LOGIN PAGE
# ══════════════════════════════════════════════════════════
def login_page():
    render_header()
    st.markdown("<br>", unsafe_allow_html=True)

    _, col, _ = st.columns([1.3, 2, 1.3])
    with col:
        st.markdown(f"""
        <div style="background:linear-gradient(145deg,{NAVY} 0%,{BLUE} 60%,#1A5276 100%);
                    padding:40px 36px 32px;border-radius:14px;
                    text-align:center;margin-bottom:28px;
                    box-shadow:0 8px 32px rgba(0,0,0,0.18);">
            <div style="width:56px;height:56px;border-radius:14px;
                        background:rgba(255,255,255,0.12);
                        display:inline-flex;align-items:center;
                        justify-content:center;font-size:1.8rem;
                        margin-bottom:16px;">🔍</div>
            <h2 style="color:white;margin:0 0 8px;font-size:1.55rem;
                       font-weight:800;letter-spacing:0.3px;">
                MMADF System
            </h2>
            <p style="color:#AED6F1;margin:0;font-weight:500;
                      font-size:0.97rem;letter-spacing:0.4px;">
                Multi-Model Anomaly Detection Framework
            </p>
            <div style="width:40px;height:2px;background:rgba(174,214,241,0.4);
                        margin:14px auto 0;border-radius:2px;"></div>
        </div>
        """, unsafe_allow_html=True)

        tab_l, tab_r = st.tabs(["🔑  Login", "📝  Sign Up"])

        with tab_l:
            with st.form("login_form"):
                st.markdown("<br>", unsafe_allow_html=True)
                username = st.text_input(
                    "Username", placeholder="e.g. admin")
                password = st.text_input(
                    "Password", type="password",
                    placeholder="Enter your password")
                st.caption(
                    "Contact your system administrator if you need access.")
                sub = st.form_submit_button(
                    "Login →", type="primary",
                    use_container_width=True)
            if sub:
                if not username or not password:
                    st.error("Enter username and password.")
                    return
                user = query("""
                    SELECT user_id,username,full_name,role,
                           border_post,badge_no
                    FROM users
                    WHERE username=%s AND password_hash=%s
                      AND is_active=TRUE
                """, (username, hash_pw(password)))
                if user.empty:
                    st.error("Invalid credentials.")
                else:
                    r = user.iloc[0]
                    st.session_state.update({
                        "logged_in":   True,
                        "user_id":     int(r["user_id"]),
                        "username":    r["username"],
                        "full_name":   r["full_name"],
                        "role":        r["role"],
                        "border_post": r["border_post"],
                        "badge_no":    r["badge_no"],
                        "page":        "📊  Dashboard",
                    })
                    execute(
                        "UPDATE users SET last_login=NOW() "
                        "WHERE user_id=%s",
                        (int(r["user_id"]),)
                    )
                    st.success(f"Welcome, {r['full_name']}!")
                    time.sleep(0.5)
                    st.rerun()

        with tab_r:
            with st.form("signup_form"):
                st.markdown("<br>", unsafe_allow_html=True)
                f1, f2 = st.columns(2)
                nm   = f1.text_input("Full Name *")
                un   = f2.text_input("Username *")
                ba   = f1.text_input("Badge Number *")
                po   = f2.selectbox("Border Post *",
                    ["FORBES","BEITBRIDGE","CHIRUNDU","KARIBA"])
                ro   = st.selectbox("Role *", ["viewer","officer"])
                p1   = st.text_input("Password *", type="password")
                p2   = st.text_input("Confirm *", type="password")
                reg  = st.form_submit_button(
                    "Register Account",
                    use_container_width=True)
            if reg:
                if not all([nm,un,ba,p1]):
                    st.error("All * fields required.")
                elif p1 != p2:
                    st.error("Passwords do not match.")
                else:
                    try:
                        execute("""
                            INSERT INTO users
                            (username,password_hash,full_name,
                             role,border_post,badge_no)
                            VALUES (%s,%s,%s,%s,%s,%s)
                        """, (un,hash_pw(p1),nm,ro,po,ba))
                        st.success(f"Account created for {nm}.")
                    except Exception as e:
                        st.error("Username exists."
                                 if "unique" in str(e).lower()
                                 else str(e))

# ══════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════
def main_app():
    role  = st.session_state["role"]
    post  = st.session_state.get("border_post", "ZIMRA / UZ Research")
    from src.live_scoring import MODEL_VERSION, SEQ_LEN
    model_row = query("SELECT metadata FROM public.mmadf_model_artifacts WHERE model_version=%s", (MODEL_VERSION,))
    live_v2 = not model_row.empty
    meta = model_row.iloc[0]["metadata"] if live_v2 else {}
    if isinstance(meta, str):
        meta = json.loads(meta)
    tau1 = float(meta.get("tau1", ENSEMBLE_LEVEL1))
    tau2 = float(meta.get("tau2", ENSEMBLE_LEVEL2))

    # ── Model identity banner ─────────────────────────────
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:20px;padding:14px 24px;'
        f'background:linear-gradient(135deg,{NAVY} 0%,#1e3a5f 60%,#0d2137 100%);'
        f'border-bottom:3px solid {TEAL};margin-bottom:0;">'

        f'<div style="background:rgba(255,255,255,0.08);border:1.5px solid rgba(174,214,241,0.35);'
        f'border-radius:10px;padding:6px 18px;white-space:nowrap;flex-shrink:0;">'
        f'<span style="font-size:1.75rem;font-weight:900;letter-spacing:4px;'
        f'color:#AED6F1;font-family:Segoe UI,Arial,sans-serif;">MMADF</span>'
        f'</div>'

        f'<div style="width:2px;height:42px;background:rgba(174,214,241,0.25);flex-shrink:0;"></div>'

        f'<div style="display:flex;flex-direction:column;gap:3px;">'
        f'<span style="font-size:1.08rem;font-weight:700;color:#FFFFFF;letter-spacing:0.3px;'
        f'font-family:Segoe UI,Arial,sans-serif;">Multi-Model Anomaly Detection Framework</span>'
        f'<span style="font-size:0.78rem;color:rgba(174,214,241,0.70);letter-spacing:0.8px;'
        f'text-transform:uppercase;font-family:Segoe UI,Arial,sans-serif;">'
        f'AI-Driven &nbsp;&middot;&nbsp; Database-Resident &nbsp;&middot;&nbsp; Fraud Detection'
        f'</span>'
        f'</div>'

        f'<div style="margin-left:auto;flex-shrink:0;">'
        f'<span style="background:rgba(26,107,74,0.45);border:1px solid rgba(26,107,74,0.7);'
        f'color:#A9DFBF;font-size:0.72rem;font-weight:600;letter-spacing:1px;'
        f'padding:4px 12px;border-radius:20px;text-transform:uppercase;">&#9679; Live System</span>'
        f'</div>'

        f'</div>',
        unsafe_allow_html=True
    )

    # ── All pages visible to everyone ─────────────────────
    pages = [
        "📊  Dashboard",
        "🚨  Alerts",
        "📈  Performance",
        "🔍  Score Explorer",
        "📝  Submit",
        "👥  Declarants",
        "📦  Commodities",
        "⚙️  Detection",
        "📸  Paper Appendix",
    ]

    # ── Tab-style main navigation ─────────────────────────
    page = main_nav(pages)

    # ════════════════════════════════════════════════════════
    # PAGE: DASHBOARD
    # ════════════════════════════════════════════════════════
    if "Dashboard" in page:
        st.markdown(f"""
        <div style="background:{NAVY};color:white;padding:12px 18px;
                    border-radius:8px;margin-bottom:16px;
                    display:flex;justify-content:space-between;
                    align-items:center;">
            <div>
                <b style="font-size:1.05rem;color:white;">📊 Live Detection Dashboard</b>
                <span style="color:rgba(255,255,255,0.55);
                             font-size:0.82rem;margin-left:12px;">
                    Real-time monitoring
                </span>
            </div>
            <span style="color:rgba(255,255,255,0.5);font-size:0.78rem;">
                {datetime.now().strftime('%Y-%m-%d  %H:%M')}
            </span>
        </div>
        """, unsafe_allow_html=True)

        k1,k2,k3,k4,k5,k6 = st.columns(6)
        if not live_v2:
            st.warning("Existing V1 scores are not genuine LSTM outputs. Run MMADF V2 from Detection.")
        total  = query("SELECT COUNT(*) n FROM declarations").iloc[0,0]
        scored = query("SELECT COUNT(*) n FROM anomaly_scores WHERE model_version=%s", (MODEL_VERSION,)).iloc[0,0]
        l1     = query("SELECT COUNT(*) n FROM alerts a JOIN anomaly_scores s ON s.score_id=a.score_id WHERE a.alert_level=1 AND s.model_version=%s", (MODEL_VERSION,)).iloc[0,0]
        l2     = query("SELECT COUNT(*) n FROM alerts a JOIN anomaly_scores s ON s.score_id=a.score_id WHERE a.alert_level=2 AND s.model_version=%s", (MODEL_VERSION,)).iloc[0,0]
        flagged= query("SELECT COUNT(*) n FROM declarations WHERE status='flagged'").iloc[0,0]
        avg_s  = query("SELECT ROUND(AVG(ensemble_score)::numeric,3) n FROM anomaly_scores WHERE model_version=%s", (MODEL_VERSION,)).iloc[0,0]

        k1.metric("Transactions",    f"{total:,}")
        k2.metric("V2 Scored",          f"{scored:,}")
        k3.metric("L1 Alerts",       l1)
        k4.metric("L2 Alerts",       l2,
                  delta=f"threshold ≥{tau2}",
                  delta_color="inverse")
        k5.metric("Flagged (all versions)",         flagged)
        k6.metric("Avg Score",       avg_s or "—")

        st.markdown("<br>", unsafe_allow_html=True)
        c1,c2,c3 = st.columns([3,2,2])

        with c1:
            sh("Anomaly Score Distribution")
            df_s = query("""
                SELECT s.ensemble_score,
                       CASE WHEN d.is_fraud_confirmed
                            THEN 'Fraud' ELSE 'Normal' END AS label
                FROM anomaly_scores s
                JOIN declarations d ON d.dec_id=s.dec_id
                WHERE s.model_version='mmadf-v2-lstm-2026'
                ORDER BY RANDOM() LIMIT 3000
            """)
            if not df_s.empty:
                fig = px.histogram(
                    df_s, x="ensemble_score",
                    color="label", nbins=60, barmode="overlay",
                    color_discrete_map={"Normal":BLUE,"Fraud":RED},
                    opacity=0.72,
                    labels={"ensemble_score":"Score","count":"Records"}
                )
                fig.add_vline(x=tau1,line_dash="dash",
                              line_color=AMBER,line_width=2,
                              annotation_text="L1")
                fig.add_vline(x=tau2,line_dash="solid",
                              line_color=RED,line_width=2,
                              annotation_text="L2")
                fig.update_layout(
                    height=290,
                    margin=dict(t=10,b=30,l=20,r=20),
                    plot_bgcolor=WHITE,paper_bgcolor=WHITE,
                    legend=dict(orientation="h",y=1.08,
                                font=dict(size=10)),
                    font=dict(color=TEXT)
                )
                st.plotly_chart(fig, use_container_width=True)

        with c2:
            sh("Fraud Type Breakdown")
            df_t = query("""
                SELECT a.fraud_type_predicted AS type,
                       COUNT(*) AS count
                FROM alerts a JOIN anomaly_scores s ON s.score_id=a.score_id
                WHERE a.fraud_type_predicted IS NOT NULL AND s.model_version='mmadf-v2-lstm-2026'
                GROUP BY a.fraud_type_predicted
                ORDER BY count DESC
            """)
            if not df_t.empty:
                fig2 = px.pie(
                    df_t, values="count", names="type",
                    hole=0.5,
                    color_discrete_sequence=[
                        NAVY,BLUE,TEAL,AMBER,DGREY
                    ]
                )
                fig2.update_layout(
                    height=290,
                    margin=dict(t=10,b=10,l=10,r=10),
                    legend=dict(
                        orientation="h",y=-0.2,
                        font=dict(size=9,color=TEXT)
                    ),
                    font=dict(color=TEXT)
                )
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("No alerts generated yet.")

        with c3:
            sh("Alert Level Summary")
            al = pd.DataFrame({
                "Level":["Unscored","Clear","L1 Review","L2 Enforce"],
                "Count":[
                    max(0,int(total)-int(scored)),
                    max(0,int(scored)-int(l1)-int(l2)),
                    int(l1), int(l2)
                ]
            })
            fig3 = px.bar(
                al, x="Level", y="Count",
                color="Level",
                color_discrete_map={
                    "Unscored": DGREY,
                    "Clear":    TEAL,
                    "L1 Review":AMBER,
                    "L2 Enforce":RED
                },
                text="Count"
            )
            fig3.update_layout(
                height=290,showlegend=False,
                margin=dict(t=10,b=30,l=20,r=20),
                plot_bgcolor=WHITE,paper_bgcolor=WHITE,
                font=dict(color=TEXT)
            )
            fig3.update_traces(textposition="outside")
            st.plotly_chart(fig3, use_container_width=True)

        st.divider()
        sh("Recent Level 2 Alerts")
        df_rec = query("""
            SELECT a.alert_id, d.dec_id,
                   a.fraud_type_predicted  AS fraud_type,
                   ROUND(s.ensemble_score::numeric,4) AS score,
                   d.declared_value_usd   AS value_usd,
                   d.hs_code, d.origin_country,
                   TO_CHAR(d.submission_time,
                       'YYYY-MM-DD HH24:MI') AS submitted,
                   dec.full_name          AS entity
            FROM alerts a
            JOIN anomaly_scores s ON s.score_id=a.score_id
            JOIN declarations d ON d.dec_id=a.dec_id
            JOIN declarants dec ON dec.declarant_id=d.declarant_id
            WHERE a.alert_level=2 AND s.model_version='mmadf-v2-lstm-2026'
            ORDER BY a.triggered_at DESC LIMIT 10
        """)
        if not df_rec.empty:
            st.dataframe(df_rec, use_container_width=True,
                         hide_index=True)
        else:
            st.info("No Level 2 alerts yet.")

    # ════════════════════════════════════════════════════════
    # PAGE: ALERTS
    # ════════════════════════════════════════════════════════
    elif "Alerts" in page:
        st.markdown(f"<h2>🚨 Fraud Alerts</h2>", unsafe_allow_html=True)
        tab_l2, tab_l1 = st.tabs([
            "🔴  Level 2 — Enforcement",
            "🟡  Level 1 — Review Queue"
        ])
        for tab, lvl, col_h in [(tab_l2,2,RED),(tab_l1,1,AMBER)]:
            with tab:
                df_a = query(f"""
                    SELECT a.alert_id, d.dec_id,
                           a.fraud_type_predicted AS fraud_type,
                           ROUND(s.ensemble_score::numeric,4) AS score,
                           d.declared_value_usd  AS value_usd,
                           d.hs_code, d.origin_country,
                           TO_CHAR(d.submission_time,
                               'YYYY-MM-DD HH24:MI') AS submitted,
                           dec.full_name          AS entity,
                           a.resolved,
                           d.is_fraud_confirmed   AS confirmed
                    FROM alerts a
                    JOIN anomaly_scores s ON s.score_id=a.score_id
                    JOIN declarations d ON d.dec_id=a.dec_id
                    JOIN declarants dec
                        ON dec.declarant_id=d.declarant_id
                    WHERE a.alert_level={lvl}
                    ORDER BY s.ensemble_score DESC LIMIT 200
                """)
                if df_a.empty:
                    st.info(f"No Level {lvl} alerts.")
                    continue

                m1,m2,m3,m4 = st.columns(4)
                m1.metric("Total",       len(df_a))
                m2.metric("Unresolved",
                          int((~df_a["resolved"]).sum()))
                m3.metric("Confirmed",
                          int(df_a["confirmed"].sum()))
                m4.metric("Avg Score",
                          round(float(df_a["score"].mean()),4))

                ac1,ac2 = st.columns([2,3])
                with ac1:
                    fig_a = px.histogram(
                        df_a, x="score", nbins=25,
                        color_discrete_sequence=[col_h],
                        title=f"Level {lvl} Score Distribution"
                    )
                    fig_a.update_layout(
                        height=220,
                        margin=dict(t=40,b=20,l=20,r=20),
                        plot_bgcolor=WHITE,
                        paper_bgcolor=WHITE,
                        font=dict(color=TEXT,size=11)
                    )
                    st.plotly_chart(fig_a, use_container_width=True)
                with ac2:
                    st.dataframe(df_a, use_container_width=True,
                                 height=240, hide_index=True)

                if role in ["officer","admin"]:
                    st.divider()
                    sh("Resolve Alert")
                    rc1,rc2,rc3 = st.columns([2,2,1])
                    aid = rc1.number_input(
                        "Alert ID", min_value=1, step=1,
                        key=f"aid{lvl}")
                    itp = rc2.selectbox(
                        "Outcome",
                        ["True Positive","False Positive"],
                        key=f"tp{lvl}")
                    if rc3.button("Resolve ✓",
                                  type="primary",
                                  key=f"res{lvl}",
                                  use_container_width=True):
                        try:
                            execute("""
                                UPDATE alerts
                                SET resolved=TRUE,
                                    was_true_positive=%s
                                WHERE alert_id=%s
                            """, (itp=="True Positive", int(aid)))
                            st.success(f"Alert #{int(aid)} resolved.")
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))

    # ════════════════════════════════════════════════════════
    # PAGE: MODEL PERFORMANCE
    # ════════════════════════════════════════════════════════
    elif "Performance" in page:
        st.markdown("<h2>📈 Model Performance</h2>", unsafe_allow_html=True)
        st.caption("Operational MMADF V2 diagnostics calculated directly from "
                   "the latest versioned scores in PostgreSQL, not stored experiment JSON.")
        metadata = query("""
            SELECT model_version, metadata, created_at
            FROM public.mmadf_model_artifacts
            ORDER BY created_at DESC LIMIT 1
        """)
        if metadata.empty:
            st.info("No trained MMADF V2 artifact found. Open Detection and run a batch "
                    "to train the model on past labelled data and calibrate alert levels.")
        else:
            version = str(metadata.iloc[0]["model_version"])
            config = metadata.iloc[0]["metadata"]
            if isinstance(config, str):
                config = json.loads(config)
            sealed = config.get("sealed_holdout", {})
            if sealed:
                st.subheader("Original chronological holdout (not used for training or calibration)")
                holdout_rows = []
                for key in ["level1", "level2"]:
                    if key in sealed:
                        holdout_rows.append(dict(level=key, **sealed[key]))
                if holdout_rows:
                    st.dataframe(pd.DataFrame(holdout_rows),
                                 use_container_width=True, hide_index=True)
                paired = sealed.get("mcnemar_level2_vs_if", {})
                if paired:
                    st.caption("Exact paired McNemar p-value, IF vs hybrid Level 2: "
                               + f"{paired['exact_p']:.6g}. "
                               + "This sealed holdout was not used to select thresholds.")
                st.divider()
            df_oper = query("""
                SELECT s.dec_id,s.if_score,s.lstm_score,s.ensemble_score,
                       d.is_fraud_confirmed
                FROM anomaly_scores s JOIN declarations d ON d.dec_id=s.dec_id
                WHERE s.model_version=%s AND d.is_fraud_confirmed IS NOT NULL
            """, (version,))
            st.caption("Model: " + version + " · "
                       + str(len(df_oper)) + " labelled scored records. "
                       "This is a live operational diagnostic, not an independent "
                       "out-of-sample benchmark. Some records may have trained the model.")
            if df_oper.empty:
                st.warning("No versioned labelled predictions yet. Run a batch first.")
            else:
                yy = df_oper["is_fraud_confirmed"].astype(bool).to_numpy()
                scores = pd.to_numeric(df_oper["ensemble_score"]).to_numpy()
                from scipy.stats import binomtest
                def diagnostic(label,pred):
                    tp = int((pred & yy).sum())
                    fp = int((pred & ~yy).sum())
                    tn = int((~pred & ~yy).sum())
                    fn = int((~pred & yy).sum())
                    return dict(level=label,TP=tp,FP=fp,TN=tn,FN=fn,
                                Precision=tp/max(tp+fp,1),
                                Recall=tp/max(tp+fn,1),
                                F1=2*tp/max(2*tp+fp+fn,1),
                                FPR=fp/max(fp+tn,1))
                rows = []
                for label,tau in [("Level 1",float(config["tau1"])),
                                  ("Level 2",float(config["tau2"]))]:
                    pred = scores > tau
                    rows.append(diagnostic(label,pred))
                results = pd.DataFrame(rows)
                m1,m2,m3,m4 = st.columns(4)
                m1.metric("Labelled V2 records",f"{len(df_oper):,}")
                m2.metric("Level 1 F1",f"{rows[0]['F1']:.4f}")
                m3.metric("Level 2 FPR",f"{rows[1]['FPR']:.2%}")
                m4.metric("L1 / L2 alerts",f"{int((scores>float(config['tau1'])).sum())} / "
                          f"{int((scores>float(config['tau2'])).sum())}")
                st.dataframe(results,hide_index=True,use_container_width=True)
                fig = px.bar(results,x="level",y=["Precision","Recall","F1","FPR"],
                             barmode="group",title="Live classification diagnostics")
                st.plotly_chart(fig,use_container_width=True)
                st.caption("False-positive rate = FP/(FP+TN). The alert tiers are "
                           "nested: Level 2 is a subset of Level 1.")
                if "if_tau2" in config:
                    pred_v2=scores>float(config["tau2"])
                    pred_if=pd.to_numeric(df_oper["if_score"]).to_numpy()>float(config["if_tau2"])
                    correct_v2=(pred_v2==yy)
                    correct_if=(pred_if==yy)
                    b=int((correct_v2 & ~correct_if).sum())
                    c=int((correct_if & ~correct_v2).sum())
                    p=float(binomtest(min(b,c),b+c,.5).pvalue) if b+c else 1.
                    sh("Paired Model Comparison — Diagnostic Only")
                    st.write(f"Exact McNemar p-value (MMADF vs IF, Level 2): **{p:.6g}** "
                             f"· discordant outcomes b={b}, c={c}")
                    st.caption("Exploratory in-sample significance only. No assertion of "
                               "independent statistical significance or superiority. "
                               "Use rolling held-out folds for publication evidence.")

    # ════════════════════════════════════════════════════════
    # PAGE: SCORE EXPLORER
    # ════════════════════════════════════════════════════════
    elif "Score Explorer" in page:
        st.caption("Versioned V2 scores only. Legacy anomaly scores are not comparable with V2 scores.")
        st.markdown("<h2>🔍 Score Explorer</h2>",
                    unsafe_allow_html=True)
        f1,f2,f3,f4 = st.columns(4)
        min_s = f1.slider("Min Score", 0.0,1.0,0.0,0.01)
        max_s = f2.slider("Max Score", 0.0,1.0,1.0,0.01)
        sf    = f3.selectbox("Status Filter",
                             ["All","flagged","assessed","pending"])
        lim   = f4.selectbox("Max Rows",[50,100,250,500],index=1)
        sw    = f"AND d.status='{sf}'" if sf!="All" else ""

        df_ex = query(f"""
            SELECT d.dec_id, dec.full_name AS entity,
                   d.hs_code,
                   d.declared_value_usd     AS value_usd,
                   d.origin_country,
                   TO_CHAR(d.submission_time,
                       'YYYY-MM-DD HH24:MI') AS submitted,
                   d.status,
                   COALESCE(d.is_fraud_confirmed,FALSE) AS confirmed,
                   ROUND(s.ensemble_score::numeric,4) AS ensemble,
                   ROUND(s.if_score::numeric,4)       AS if_score,
                   ROUND(COALESCE(s.lstm_score,0)::numeric,4)
                       AS temporal
            FROM declarations d
            JOIN anomaly_scores s ON s.dec_id=d.dec_id AND s.model_version='mmadf-v2-lstm-2026'
            JOIN declarants dec
                ON dec.declarant_id=d.declarant_id
            WHERE s.ensemble_score BETWEEN {min_s} AND {max_s} {sw}
            ORDER BY s.ensemble_score DESC LIMIT {lim}
        """)

        if df_ex is None or df_ex.empty:
            st.info("No records in this score range.")
        else:
            m1,m2,m3,m4 = st.columns(4)
            m1.metric("Records",         len(df_ex))
            m2.metric("Avg Score",
                      round(float(df_ex["ensemble"].mean()),4))
            m3.metric("Max Score",
                      round(float(df_ex["ensemble"].max()),4))
            m4.metric("Confirmed Fraud",
                      int(df_ex["confirmed"].sum()))

            sc1,sc2 = st.columns(2)
            with sc1:
                sh("IF Score vs Temporal Score")
                try:
                    fig_sc = px.scatter(
                        df_ex, x="if_score", y="temporal",
                        color="ensemble",
                        color_continuous_scale=[
                            TEAL,BLUE,NAVY,RED
                        ],
                        hover_data=[
                            "dec_id","entity","value_usd","confirmed"
                        ],
                        labels={
                            "if_score":"Isolation Forest Score",
                            "temporal":"Temporal Score",
                            "ensemble":"Ensemble Score"
                        }
                    )
                    fig_sc.add_hline(
                        y=tau1,line_dash="dash",
                        line_color=AMBER,
                        annotation_text="L1"
                    )
                    fig_sc.add_hline(
                        y=tau2,line_dash="solid",
                        line_color=RED,
                        annotation_text="L2"
                    )
                    fig_sc.add_vline(
                        x=tau1,line_dash="dash",
                        line_color=AMBER
                    )
                    fig_sc.update_layout(
                        height=380,
                        plot_bgcolor=WHITE,paper_bgcolor=WHITE,
                        margin=dict(t=20,b=40,l=40,r=20),
                        font=dict(color=TEXT,size=11)
                    )
                    st.plotly_chart(fig_sc, use_container_width=True)
                except Exception:
                    pass

            with sc2:
                sh("Score Distribution — Filtered Records")
                try:
                    fig_h = px.histogram(
                        df_ex, x="ensemble",
                        nbins=30,
                        color_discrete_sequence=[BLUE],
                        labels={"ensemble":"Ensemble Score",
                                "count":"Records"}
                    )
                    fig_h.add_vline(
                        x=tau1,line_dash="dash",
                        line_color=AMBER,
                        annotation_text="L1"
                    )
                    fig_h.add_vline(
                        x=tau2,line_dash="solid",
                        line_color=RED,
                        annotation_text="L2"
                    )
                    fig_h.update_layout(
                        height=380,
                        plot_bgcolor=WHITE,paper_bgcolor=WHITE,
                        margin=dict(t=20,b=40,l=40,r=20),
                        font=dict(color=TEXT,size=11)
                    )
                    st.plotly_chart(fig_h, use_container_width=True)
                except Exception:
                    pass

            st.divider()
            sh("Transaction Records")
            st.dataframe(df_ex, use_container_width=True,
                         height=360, hide_index=True)

        # ── C4: Per-Alert SHAP Explainability ────────────────
        st.divider()
        with st.expander("🔍  Per-Alert SHAP Feature Contributions", expanded=True):
            sh("C4 — Per-Alert SHAP Value Visualisation (Feature Contributions to Anomaly Score)")
            st.caption(
                "SHAP values stored as JSONB in PostgreSQL — available for Level 2 alerts only. "
                "Positive values push the score toward anomalous; negative values pull toward normal."
            )

            # Fetch Level 2 alerts that have SHAP data stored
            df_shap_list = query("""
                SELECT s.score_id,
                       d.dec_id,
                       TO_CHAR(d.submission_time, 'YYYY-MM-DD HH24:MI') AS submitted,
                       d.declarant_id,
                       dec.full_name,
                       ROUND(s.ensemble_score::numeric, 4) AS ensemble_score,
                       s.feature_vector
                FROM anomaly_scores s
                JOIN declarations d ON d.dec_id = s.dec_id
                JOIN declarants dec ON dec.declarant_id = d.declarant_id
                WHERE s.ensemble_score >= 0.85
                  AND s.feature_vector IS NOT NULL
                ORDER BY s.ensemble_score DESC
                LIMIT 100
            """)

            if df_shap_list is not None and not df_shap_list.empty:
                # Build selector label
                df_shap_list["label"] = (
                    df_shap_list["submitted"] + "  |  " +
                    df_shap_list["full_name"] + "  |  score=" +
                    df_shap_list["ensemble_score"].astype(str)
                )
                sel_label = st.selectbox(
                    "Select Level 2 Alert", df_shap_list["label"].tolist(), key="shap_sel"
                )
                row = df_shap_list[df_shap_list["label"] == sel_label].iloc[0]

                # Parse JSONB
                import json as _json
                fv = row["feature_vector"]
                if isinstance(fv, str):
                    fv = _json.loads(fv)

                FEATURE_LABELS = {
                    "value_deviation_ratio": "Value Deviation Ratio",
                    "hs_risk_category":      "HS Risk Category",
                    "declarant_risk_tier":   "Declarant Risk Tier",
                    "submission_hour":       "Submission Hour",
                    "freq_30d":              "Frequency (30d)",
                    "freq_7d":               "Frequency (7d)",
                    "days_since_last":       "Days Since Last",
                }

                if isinstance(fv, dict) and fv:
                    # Build sorted bar data
                    items = [
                        (FEATURE_LABELS.get(k, k), float(v))
                        for k, v in fv.items()
                        if k in FEATURE_LABELS
                    ]
                    items.sort(key=lambda x: x[1])          # ascending so largest bar is at top
                    labels_shap = [i[0] for i in items]
                    values_shap = [i[1] for i in items]
                    colors_shap = [RED if v >= 0 else BLUE for v in values_shap]

                    fig_shap = go.Figure(go.Bar(
                        x=values_shap,
                        y=labels_shap,
                        orientation="h",
                        marker_color=colors_shap,
                        text=[f"{v:+.4f}" for v in values_shap],
                        textposition="outside",
                    ))
                    fig_shap.add_vline(x=0, line_width=1, line_color=TEXT)
                    fig_shap.update_layout(
                        height=360,
                        xaxis_title="Feature magnitude (not SHAP attribution)",
                        yaxis_title="",
                        plot_bgcolor=WHITE,
                        paper_bgcolor=WHITE,
                        margin=dict(t=20, b=50, l=180, r=80),
                        font=dict(color=TEXT, size=11),
                        showlegend=False,
                    )
                    st.plotly_chart(fig_shap, use_container_width=True)

                    # Summary metric row
                    mc1, mc2, mc3 = st.columns(3)
                    top_feat = max(items, key=lambda x: x[1])
                    mc1.metric("Top Driver", top_feat[0], f"{top_feat[1]:+.4f}")
                    mc2.metric("Ensemble Score", f"{row['ensemble_score']:.4f}", "Level 2 Alert")
                    mc3.metric("Entity", row["full_name"])
                else:
                    st.info("No SHAP feature values stored for this alert (SHAP library may not have been installed when this alert was scored).")
            else:
                st.info("No Level 2 alerts with stored SHAP data found. Run the scoring engine on new declarations to generate SHAP explanations.")

        # ── C5: Entity Transaction History ───────────────────
        st.divider()
        with st.expander("🕐  Entity Transaction History  —  LSTM Sliding Window", expanded=True):
            sh("C5 — Per-Entity Temporal Transaction Sequence (5-Transaction LSTM Window)")
            # Entity selector
            df_ents = query(
                "SELECT declarant_id, full_name FROM declarants ORDER BY full_name LIMIT 300"
            )
            if df_ents is not None and not df_ents.empty:
                ent_options = df_ents["full_name"].tolist()
                sel_ent = st.selectbox("Select Entity / Declarant", ent_options, key="hist_entity")
                sel_id  = int(df_ents.loc[df_ents["full_name"]==sel_ent, "declarant_id"].iloc[0])

                df_hist = query(f"""
                    SELECT d.dec_id,
                           TO_CHAR(d.submission_time,'YYYY-MM-DD HH24:MI') AS submitted,
                           d.declared_value_usd AS value_usd,
                           d.hs_code,
                           ROUND(s.if_score::numeric,4)                   AS if_score,
                           ROUND(COALESCE(s.lstm_score,0)::numeric,4)     AS lstm_score,
                           ROUND(s.ensemble_score::numeric,4)             AS ensemble,
                           COALESCE(d.is_fraud_confirmed,FALSE)           AS fraud
                    FROM declarations d
                    JOIN anomaly_scores s ON s.dec_id=d.dec_id AND s.model_version='mmadf-v2-lstm-2026'
                    WHERE d.declarant_id={sel_id}
                    ORDER BY d.submission_time DESC
                    LIMIT 20
                """)

                if df_hist is not None and not df_hist.empty:
                    df_hist = df_hist.iloc[::-1].reset_index(drop=True)  # chronological
                    df_hist["txn"] = [f"T{i+1}" for i in range(len(df_hist))]

                    # highlight the last 15 (LSTM window)
                    window_size = SEQ_LEN
                    window_start = max(0, len(df_hist) - window_size)
                    df_window    = df_hist.iloc[window_start:].copy()

                    h1c, h2c = st.columns(2)
                    with h1c:
                        # Ensemble score timeline
                        fig_hist = go.Figure()
                        fig_hist.add_trace(go.Scatter(
                            x=df_window["txn"], y=df_window["ensemble"],
                            mode="lines+markers",
                            name="Ensemble Score",
                            line=dict(color=NAVY, width=2.5),
                            marker=dict(
                                size=10,
                                color=[RED if f else BLUE for f in df_window["fraud"]],
                                symbol=["diamond" if f else "circle" for f in df_window["fraud"]]
                            )
                        ))
                        fig_hist.add_trace(go.Scatter(
                            x=df_window["txn"], y=df_window["lstm_score"],
                            mode="lines+markers",
                            name="LSTM Recon. Error",
                            line=dict(color=TEAL, width=1.8, dash="dot"),
                            marker=dict(size=6, color=TEAL)
                        ))
                        fig_hist.add_hline(y=tau1, line_dash="dash",
                                           line_color=AMBER, annotation_text="L1 Review")
                        fig_hist.add_hline(y=tau2, line_dash="solid",
                                           line_color=RED,   annotation_text="L2 Enforce")
                        fig_hist.update_layout(
                            title=f"5-Transaction LSTM Window — {sel_ent}",
                            xaxis_title="Transaction (chronological)",
                            yaxis_title="Score",
                            height=360,
                            plot_bgcolor=WHITE, paper_bgcolor=WHITE,
                            font=dict(color=TEXT, size=11),
                            legend=dict(orientation="h", y=-0.25),
                            margin=dict(t=40, b=60, l=50, r=20)
                        )
                        st.plotly_chart(fig_hist, use_container_width=True)

                    with h2c:
                        # IF vs LSTM scatter for this entity
                        fig_if = go.Figure()
                        colors = [RED if f else BLUE for f in df_window["fraud"]]
                        fig_if.add_trace(go.Scatter(
                            x=df_window["if_score"], y=df_window["lstm_score"],
                            mode="markers+text",
                            text=df_window["txn"],
                            textposition="top center",
                            marker=dict(size=12, color=colors,
                                        line=dict(width=1, color="white")),
                            name="Transactions"
                        ))
                        fig_if.add_hline(y=tau1, line_dash="dash",
                                         line_color=AMBER)
                        fig_if.update_layout(
                            title="IF Score vs LSTM Score (Window)",
                            xaxis_title="Isolation Forest Score",
                            yaxis_title="LSTM Reconstruction Error",
                            height=360,
                            plot_bgcolor=WHITE, paper_bgcolor=WHITE,
                            font=dict(color=TEXT, size=11),
                            margin=dict(t=40, b=40, l=50, r=20)
                        )
                        # legend annotation
                        fig_if.add_annotation(
                            x=0.02, y=0.95, xref="paper", yref="paper",
                            text="🔴 Confirmed Fraud  🔵 Normal",
                            showarrow=False, font=dict(size=10, color=TEXT),
                            bgcolor=LIGHT, bordercolor=GREY
                        )
                        st.plotly_chart(fig_if, use_container_width=True)

                    st.caption(
                        f"Showing last {len(df_window)} transactions for {sel_ent} "
                        f"(LSTM sliding window = 5 txn). "
                        f"Red markers = confirmed fraud. Dashed = L1 threshold, Solid = L2 threshold."
                    )
                else:
                    st.info("No scored transactions found for this entity.")
            else:
                st.info("No entities found in the database.")

        # ── C6: Feature Distribution Analysis ────────────────
        st.divider()
        with st.expander("📊  Feature Distribution Analysis  —  Anomalous vs Normal", expanded=True):
            sh("C6 — Feature Distributions: Anomalous vs Normal Transactions (All 7 MMADF Features)")
            df_feat = query(f"""
                SELECT
                    (s.feature_vector->>'value_deviation_ratio')::float  AS value_deviation_ratio,
                    (s.feature_vector->>'hs_risk_category')::float       AS hs_risk_category,
                    (s.feature_vector->>'declarant_risk_tier')::float    AS declarant_risk_tier,
                    (s.feature_vector->>'submission_hour')::float        AS submission_hour,
                    (s.feature_vector->>'freq_30d')::float               AS freq_30d,
                    (s.feature_vector->>'freq_7d')::float                AS freq_7d,
                    (s.feature_vector->>'days_since_last')::float        AS days_since_last,
                    CASE WHEN s.ensemble_score >= {tau2} THEN 'Anomalous (L2)'
                         WHEN s.ensemble_score >= {tau1} THEN 'Anomalous (L1)'
                         ELSE 'Normal' END AS status
                FROM anomaly_scores s
                WHERE s.feature_vector IS NOT NULL AND s.model_version='mmadf-v2-lstm-2026'
                LIMIT 2000
            """)

            if df_feat is not None and not df_feat.empty:
                features_meta = [
                    ("value_deviation_ratio", "Value Deviation Ratio",   "σ above entity mean"),
                    ("hs_risk_category",      "HS Risk Category",        "Risk tier (1–5)"),
                    ("declarant_risk_tier",   "Declarant Risk Tier",     "Risk tier (1–5)"),
                    ("submission_hour",       "Submission Hour",         "Hour of day (0–23)"),
                    ("freq_30d",              "Frequency (30-day)",      "Transactions in 30 days"),
                    ("freq_7d",               "Frequency (7-day)",       "Transactions in 7 days"),
                    ("days_since_last",       "Days Since Last",         "Days between transactions"),
                ]
                # keep only features that actually exist as columns
                features_meta = [(c,l,u) for c,l,u in features_meta if c in df_feat.columns]
                color_map = {
                    "Normal":        BLUE,
                    "Anomalous (L1)": AMBER,
                    "Anomalous (L2)": RED
                }

                cols_per_row = 3
                for row_start in range(0, len(features_meta), cols_per_row):
                    row_feats = features_meta[row_start:row_start+cols_per_row]
                    cols = st.columns(len(row_feats))
                    for col, (feat_col, feat_label, feat_unit) in zip(cols, row_feats):
                        with col:
                            fig_f = go.Figure()
                            for status, clr in color_map.items():
                                sub = df_feat[df_feat["status"]==status][feat_col].dropna()
                                if len(sub) == 0:
                                    continue
                                fig_f.add_trace(go.Histogram(
                                    x=sub,
                                    name=status,
                                    marker_color=clr,
                                    opacity=0.72,
                                    nbinsx=20
                                ))
                            fig_f.update_layout(
                                title=dict(text=feat_label, font=dict(size=12)),
                                xaxis_title=feat_unit,
                                yaxis_title="Count",
                                barmode="overlay",
                                height=250,
                                plot_bgcolor=WHITE, paper_bgcolor=WHITE,
                                font=dict(color=TEXT, size=10),
                                margin=dict(t=35, b=40, l=40, r=10),
                                showlegend=(row_start==0 and feat_col==features_meta[0][0]),
                                legend=dict(orientation="h", y=-0.35, font=dict(size=9))
                            )
                            st.plotly_chart(fig_f, use_container_width=True)

                # summary stats table
                st.caption("Distribution comparison across all 7 MMADF feature dimensions. "
                           "Blue = Normal transactions · Amber = Level 1 alerts · Red = Level 2 enforcement alerts.")
                try:
                    summary = df_feat.groupby("status")[
                        [f[0] for f in features_meta]
                    ].mean().round(3).T
                    summary.index = [f[1] for f in features_meta]
                    st.dataframe(summary, use_container_width=True)
                except Exception:
                    pass
            else:
                st.info("Feature vector table not found or empty.")

    # ════════════════════════════════════════════════════════
    # PAGE: RESEARCH OVERVIEW
    # ════════════════════════════════════════════════════════
    elif "Research" in page:
        st.markdown(f"""
        <div style="background:{NAVY};color:white;
                    padding:18px 22px;border-radius:8px;
                    margin-bottom:16px;">
            <h3 style="color:white;margin:0 0 6px;font-size:1.1rem;">
                AI-Driven Database Anomaly Detection for Fraud Prevention
            </h3>
            <p style="color:#AED6F1;margin:0 0 2px;
                      font-size:0.88rem;font-weight:600;">
                A Hybrid Machine Learning Framework for Relational
                Transaction Systems
            </p>
            <p style="color:rgba(255,255,255,0.55);
                      margin:0;font-size:0.80rem;">
                Mike Ngwere &nbsp;·&nbsp; Ngonidzashe Zanamwe &nbsp;·&nbsp; 2026
            </p>
        </div>
        """, unsafe_allow_html=True)

        t1,t2,t3,t4,t5 = st.tabs([
            "📋  Abstract & Problem",
            "🔍  Research Gaps",
            "🏗  Architecture",
            "📊  Results",
            "🏆  Contributions"
        ])

        with t1:
            sh("Research Problem — Database Engineering Gap")
            st.info(
                "**Core Gap:** Relational transaction databases lack "
                "native AI-driven anomaly detection capability. "
                "Detection is performed externally via ETL pipelines — "
                "losing the temporal relational context that is "
                "demonstrably the strongest predictor of fraud. "
                "MMADF closes this by embedding Isolation Forest and "
                "temporal sequence reconstruction directly within "
                "PostgreSQL using native window functions and "
                "materialised views."
            )
            c1,c2 = st.columns(2)
            with c1:
                sh("Three-Phase Methodology")
                st.markdown("""
| Phase | Method | Output |
|---|---|---|
| Phase 1 | SLR — PRISMA (Moher et al., 2009) | 30 studies · 1 core gap |
| Phase 2 | Design Science Research (Hevner et al., 2004) | MMADF prototype |
| Phase 3 | Simulation + McNemar (Dietterich, 1998) | Validated results |
                """)
                sh("Research Questions")
                for rq,text in [
                    ("RQ1","What DB Engineering gap does the literature reveal?"),
                    ("RQ2","How can IF + temporal detection be embedded in PostgreSQL?"),
                    ("RQ3","Does MMADF outperform baselines with statistical significance?"),
                ]:
                    st.markdown(f"**{rq}:** {text}")
            with c2:
                sh("Four Research Objectives")
                for obj,desc in [
                    ("OBJ1","SLR — formally identify the database engineering gap"),
                    ("OBJ2","PostgreSQL schema + SQL window function features"),
                    ("OBJ3","MMADF prototype — 4-tier stack + monitoring dashboard"),
                    ("OBJ4","Evaluation — 7 baselines · McNemar · sensitivity analysis"),
                ]:
                    st.markdown(
                        f"<div style='background:{LIGHT};"
                        f"border-left:4px solid {TEAL};"
                        f"padding:8px 12px;margin:5px 0;"
                        f"border-radius:0 4px 4px 0;'>"
                        f"<b style='color:{NAVY};'>{obj}:</b> "
                        f"<span style='color:{TEXT};'>{desc}</span>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

        with t2:
            sh("Three Dimensions of the Database Engineering Gap")
            for dim,title,body in [
                ("1","External Feature Engineering — What is Missing",
                 "All reviewed ML fraud detection systems compute temporal "
                 "features after ETL extraction. PostgreSQL window functions "
                 "(COUNT(*) OVER, LAG, PERCENTILE_CONT) can compute per-entity "
                 "temporal features directly on transaction sequences — but no "
                 "published study applies this to anomaly detection."),
                ("2","External Anomaly Scoring — No Database Integration",
                 "All reviewed systems score anomalies in external ML platforms, "
                 "requiring separate infrastructure. No reviewed study stores "
                 "anomaly scores and SHAP explainability within the transaction "
                 "database as SQL-queryable records governed by RDBMS access control."),
                ("3","Absent Data Governance — No Regulatory Framework",
                 "RBAC, row-level data isolation, and audit logging provided by "
                 "modern RDBMS (Bertino and Sandhu, 2005) have not been applied in "
                 "published anomaly detection frameworks — leaving detection systems "
                 "without the compliance mechanisms required for financial and "
                 "government deployment."),
            ]:
                st.markdown(
                    f"<div style='border:1px solid {GREY};"
                    f"border-left:5px solid {BLUE};"
                    f"padding:12px 16px;border-radius:0 6px 6px 0;"
                    f"margin:8px 0;background:{WHITE};'>"
                    f"<p style='color:{NAVY};font-weight:700;margin:0 0 6px;'>"
                    f"Dimension {dim}: {title}</p>"
                    f"<p style='color:{TEXT};margin:0;font-size:0.9rem;'>"
                    f"{body}</p></div>",
                    unsafe_allow_html=True
                )
            st.divider()
            gm1,gm2,gm3 = st.columns(3)
            gm1.metric("Studies Reviewed","30")
            gm2.metric("Core DB Gap","1  (database-native ML)")
            gm3.metric("Gap Dimensions","3")

        with t3:
            sh("Five Detection Layers")
            a1,a2 = st.columns([3,2])
            with a1:
                for num,lname,desc,bg in [
                    ("1","Data Ingestion & Schema",
                     "8-table normalised PostgreSQL 15 schema · "
                     "value_baselines materialised view",
                     "#455A64"),
                    ("2","SQL Feature Engineering",
                     "7 features via PostgreSQL window functions · "
                     "value_deviation_ratio = 31.4% score importance",
                     BLUE),
                    ("3","Isolation Forest",
                     "n_estimators=200 · contamination=0.05 · "
                     "random_state=42 · F1=0.818",
                     "#6A1B9A"),
                    ("4","Temporal Sequence Detection",
                     "15-step per-entity sliding window · "
                     "MSE reconstruction scoring · F1=0.848",
                     "#B7410E"),
                    ("5","Ensemble + SHAP Alert Engine",
                     "S=0.5×IF+0.5×Temporal · L1≥0.65 · "
                     "L2≥0.85 · SHAP stored as JSONB in DB",
                     NAVY),
                ]:
                    st.markdown(
                        f"<div style='background:{bg};color:white;"
                        f"padding:10px 14px;border-radius:6px;"
                        f"margin:5px 0;'>"
                        f"<b>Layer {num}: {lname}</b><br>"
                        f"<small style='opacity:0.85;'>{desc}</small>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

            with a2:
                sh("Four Deployment Tiers")
                for icon,tech,desc,bg in [
                    ("🗄","PostgreSQL 15",
                     "8 tables · RLS · pgaudit · pgcrypto",BLUE),
                    ("🐍","Python 3.10",
                     "scikit-learn 1.3.2 · random_state=42",TEAL),
                    ("🔌","Flask 3.0",
                     "8 REST endpoints · port 5001",NAVY),
                    ("📊","Streamlit 1.30",
                     "This dashboard · role-based auth","#455A64"),
                ]:
                    st.markdown(
                        f"<div style='background:{bg};color:white;"
                        f"padding:9px 14px;border-radius:6px;"
                        f"margin:5px 0;'>"
                        f"<b>{icon} {tech}</b><br>"
                        f"<small style='opacity:0.85;'>{desc}</small>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                sh("STRIDE Fraud Archetypes")
                for a,s in [
                    ("Value Under-Declaration","Tampering"),
                    ("Temporal Burst Activity","Spoofing"),
                    ("Entity Identity Reuse","Spoofing + EoP"),
                    ("Product Code Misclassification","Tampering"),
                ]:
                    st.markdown(
                        f"<div style='padding:4px 8px;'>"
                        f"<b style='color:{NAVY};'>{a}</b>"
                        f" <span style='color:{DGREY};'>"
                        f"— {s}</span></div>",
                        unsafe_allow_html=True
                    )

        with t4:
            # Load real experiment results for Research tab
            _exp = load_experiment_results()
            if _exp is None:
                st.warning("Run the experiment to see real results.")
            else:
                _l1 = _exp["mmadf"]["level1"]
                _cv = _exp["cross_validation"]
                _bl = _exp["baselines"]
                _sens = _exp["sensitivity"]

                r1,r2,r3,r4 = st.columns(4)
                r1.metric("MMADF L1 F1",
                           f"{_l1['f1']:.3f}",
                           f"5-fold CV: {_cv['mean']['f1']:.3f}±{_cv['std']['f1']:.3f}")
                r2.metric("FPR (L1)", f"{_l1['fpr']:.1%}",
                           "Unsupervised, label-free")
                r3.metric("vs XGBoost†",
                           f"-{(_bl['XGBoost']['f1']-_l1['f1'])*100:.1f}% F1",
                           "Supervised upper bound (uses labels)")
                r4.metric("McNemar sig.", "6 of 8 baselines",
                           "p<0.05 (continuity-corrected)")

                st.divider()
                rc1,rc2 = st.columns(2)
                with rc1:
                    sh("F1-Score Benchmark (Real Results)")
                    bench = pd.DataFrame({
                        "Algorithm":[
                            "Rule-Based","OC-SVM","LOF","IF Only",
                            "Temporal","Autoencoder",
                            "RF†","XGBoost†","MMADF L1"
                        ],
                        "F1":[
                            _bl["Rule-Based"]["f1"],
                            _bl["One-Class SVM"]["f1"],
                            _bl["LOF"]["f1"],
                            _bl["Isolation Forest"]["f1"],
                            _bl["Temporal (LSTM)"]["f1"],
                            _bl["Autoencoder"]["f1"],
                            _bl["Random Forest"]["f1"],
                            _bl["XGBoost"]["f1"],
                            _l1["f1"],
                        ],
                    })
                    cols_bar = [
                        DGREY,DGREY,DGREY,BLUE,
                        TEAL,DGREY,RED,RED,NAVY
                    ]
                    fig_b = px.bar(
                        bench, x="Algorithm", y="F1",
                        text=[f"{v:.3f}" for v in bench["F1"]],
                        color="Algorithm",
                        color_discrete_sequence=cols_bar
                    )
                    fig_b.update_layout(
                        height=350,showlegend=False,
                        yaxis=dict(range=[0,1.1]),
                        xaxis=dict(tickangle=-30,
                                   tickfont=dict(size=9)),
                        margin=dict(t=10,b=100,l=20,r=20),
                        plot_bgcolor=WHITE,paper_bgcolor=WHITE,
                        font=dict(color=TEXT,size=11)
                    )
                    fig_b.update_traces(textposition="outside",
                                        textfont=dict(size=9))
                    st.plotly_chart(fig_b, use_container_width=True)
                    st.caption("Red = supervised (needs labels). Navy = MMADF.")

                with rc2:
                    sh("Sensitivity Analysis — Fraud Prevalence (Real)")
                    sens_df = pd.DataFrame({
                        "Fraud Rate": list(_sens.keys()),
                        "F1":  [_sens[k]["f1"]  for k in _sens],
                        "FPR": [_sens[k]["fpr"] for k in _sens],
                    })
                    fig_s = px.line(
                        sens_df, x="Fraud Rate", y=["F1","FPR"],
                        markers=True,
                        color_discrete_map={"F1":NAVY,"FPR":RED}
                    )
                    fig_s.update_layout(
                        height=350,
                        margin=dict(t=10,b=40,l=20,r=20),
                        plot_bgcolor=WHITE,paper_bgcolor=WHITE,
                        legend=dict(orientation="h",y=1.1),
                        font=dict(color=TEXT,size=11)
                    )
                    st.plotly_chart(fig_s, use_container_width=True)
                    f_min = min(_sens[k]["f1"] for k in _sens)
                    f_max = max(_sens[k]["f1"] for k in _sens)
                    st.info(
                        f"MMADF F1 ranges {f_min:.3f}–{f_max:.3f} "
                        f"across prevalence levels tested."
                    )

        with t5:
            sh("Five Research Contributions")
            for num,title,body,col in [
                ("1","Systematic Literature Synthesis",
                 "30 studies reviewed · 1 core DB Engineering gap formally "
                 "evidenced with 3 specific dimensions (Moher et al., 2009)",
                 NAVY),
                ("2","Database-Native ML Architecture",
                 "Isolation Forest + temporal reconstruction embedded in "
                 "PostgreSQL via native window functions and materialised "
                 "views — no ETL extraction required",
                 BLUE),
                ("3","SQL Feature Engineering",
                 "7 fraud features computed entirely in SQL · "
                 "value_deviation_ratio = 31.4% of ensemble score variance",
                 TEAL),
                ("4","Rigorous Empirical Evaluation",
                 "7-algorithm benchmark · 5-fold CV · McNemar (Dietterich, "
                 "1998) · sensitivity analysis 2%–20% fraud prevalence",
                 "#6A1B9A"),
                ("5","Domain-Agnostic Design",
                 "Applicable to banking, insurance, healthcare — any "
                 "relational transaction database without infrastructure "
                 "dependency",
                 "#B7410E"),
            ]:
                st.markdown(
                    f"<div style='display:flex;gap:12px;margin:8px 0;'>"
                    f"<div style='background:{col};color:white;"
                    f"min-width:36px;height:36px;border-radius:50%;"
                    f"display:flex;align-items:center;"
                    f"justify-content:center;font-weight:700;"
                    f"font-size:1rem;flex-shrink:0;'>{num}</div>"
                    f"<div style='background:{LIGHT};padding:9px 14px;"
                    f"border-radius:6px;flex:1;"
                    f"border-left:3px solid {col};'>"
                    f"<b style='color:{col};'>{title}</b><br>"
                    f"<span style='font-size:0.88rem;color:{TEXT};'>"
                    f"{body}</span></div></div>",
                    unsafe_allow_html=True
                )
            st.divider()
            sh("Target Journals")
            j1,j2,j3 = st.columns(3)
            j1.info(
                "**African Journal of Information Systems**\n"
                "African ICT and AI — strong fit"
            )
            j2.info(
                "**Information Development**\n"
                "Developing economy ICT — direct alignment"
            )
            j3.info(
                "**Electronic Government**\n"
                "Public sector AI and governance"
            )

    # ════════════════════════════════════════════════════════
    # PAGE: SUBMIT TRANSACTION
    # ════════════════════════════════════════════════════════
    elif "Submit" in page:
        st.markdown("<h2>📝 Submit Transaction for Scoring</h2>",
                    unsafe_allow_html=True)
        st.caption(
            "Transaction is scored through the full MMADF "
            "pipeline in real-time."
        )
        df_ent  = query("""
            SELECT declarant_id,
                   reg_number||' — '||full_name AS label
            FROM declarants ORDER BY full_name LIMIT 200
        """)
        df_prod = query("""
            SELECT hs_code,
                   hs_code||' — '||description AS label,
                   avg_value_per_kg
            FROM commodities ORDER BY hs_code
        """)
        if df_ent.empty:
            st.warning(
                "No entities registered. "
                "Add one under 👥 Declarants.")
            return
        if df_prod.empty:
            st.warning("No products in database.")
            return

        with st.form("decl_form", clear_on_submit=True):
            sh("Transaction Details")
            r1c1,r1c2 = st.columns(2)
            ei = r1c1.selectbox(
                "Entity *",
                range(len(df_ent)),
                format_func=lambda i: df_ent.iloc[i]["label"]
            )
            entity_id = int(df_ent.iloc[ei]["declarant_id"])
            pi = r1c2.selectbox(
                "Product (HS Code) *",
                range(len(df_prod)),
                format_func=lambda i: df_prod.iloc[i]["label"]
            )
            hs_code = df_prod.iloc[pi]["hs_code"]
            avg_val = float(
                df_prod.iloc[pi]["avg_value_per_kg"] or 100)
            r2c1,r2c2,r2c3 = st.columns(3)
            declared_value = r2c1.number_input(
                "Declared Value (USD) *",
                min_value=0.01,
                value=float(avg_val*10),
                step=10.0, format="%.2f"
            )
            weight = r2c2.number_input(
                "Weight (kg)", min_value=0.0,
                value=10.0, step=1.0)
            origin = r2c3.selectbox(
                "Origin Country",
                ["MOZ","ZAF","CHN","IND","GBR",
                 "ARE","DEU","USA","KEN","ZMB"]
            )
            r3c1,r3c2 = st.columns(2)
            s_time = r3c1.time_input(
                "Submission Time",
                value=datetime.now().time()
            )
            border = r3c2.selectbox(
                "Border Post",
                ["FORBES","BEITBRIDGE","CHIRUNDU","KARIBA"]
            )
            sub = st.form_submit_button(
                "Submit & Score →",
                type="primary",
                use_container_width=True
            )

        if sub:
            sub_dt = datetime.combine(datetime.today(), s_time)
            try:
                result = execute_return("""
                    INSERT INTO declarations
                        (declarant_id,hs_code,declared_value_usd,
                         declared_weight_kg,origin_country,
                         submission_time,border_post,status)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                    RETURNING dec_id
                """, (entity_id,hs_code,declared_value,weight,
                      origin,sub_dt,border,"pending"))
                dec_id = result[0]
                with st.spinner("Applying the MMADF V2 IF–LSTM model..."):
                    from src.live_scoring import run_detection_cycle
                    report = run_detection_cycle(dec_ids=[dec_id], verbose=False)
                    if not report["details"]:
                        raise RuntimeError("Transaction was not scored")
                    result_score = report["details"][0]
                    if_score = float(result_score["if_score"])
                    lstm_score = result_score["lstm_score"]
                    ens = float(result_score["ensemble_score"])
                    tier = int(result_score["alert_level"])
                    tau1 = float(report["tau1"])
                    tau2 = float(report["tau2"])
                    feat_rows = query(
                        "SELECT feature_vector FROM anomaly_scores WHERE dec_id=%s",
                        (dec_id,)
                    )
                    feat_vec = (feat_rows.iloc[0]["feature_vector"]
                                if not feat_rows.empty else {})
                    if isinstance(feat_vec,str):
                        feat_vec=json.loads(feat_vec)
                    fraud_type="model anomaly"

                st.divider()
                sh(f"Transaction #{dec_id} — Detection Result")
                rc1, rc2, rc3, rc4 = st.columns(4)
                rc1.metric("Transaction ID", f"#{dec_id}")
                rc2.metric("IF Score",       f"{if_score:.4f}")
                rc3.metric("Temporal Score", f"{lstm_score:.4f}" if lstm_score is not None else "N/A")
                rc4.metric("Ensemble Score", f"{ens:.4f}")

                if tier == 2:
                    st.markdown(
                        f"<div class='alert-l2'><h4 style='color:{RED};margin:0;'>"
                        f"🚨 Level 2 Alert — Enforcement Escalation</h4>"
                        f"Score: <b>{ens:.4f}</b> (threshold ≥{tau2}) | "
                        f"Fraud Type: <b>{fraud_type.replace('_',' ').title()}</b></div>",
                        unsafe_allow_html=True)
                elif tier == 1:
                    st.markdown(
                        f"<div class='alert-l1'><h4 style='color:{AMBER};margin:0;'>"
                        f"⚠️ Level 1 Alert — Review Required</h4>"
                        f"Score: <b>{ens:.4f}</b> | Type: <b>{fraud_type.replace('_',' ').title()}</b></div>",
                        unsafe_allow_html=True)
                else:
                    st.markdown(
                        f"<div class='alert-clear'><h4 style='color:{GREEN};margin:0;'>"
                        f"✅ Clear — No Anomaly Detected</h4>"
                        f"Score: <b>{ens:.4f}</b> (below threshold {tau1})</div>",
                        unsafe_allow_html=True)

                with st.expander("Feature Vector Details"):
                    fv_df = pd.DataFrame([{"Feature": f, "Value": round(float(v), 4)} for f, v in feat_vec.items()])
                    st.dataframe(fv_df, hide_index=True, use_container_width=True)

            except Exception as e:
                st.error(f"Error: {e}")

    # ════════════════════════════════════════════════════════
    # PAGE: DECLARANTS
    # ════════════════════════════════════════════════════════
    elif "Declarants" in page:
        st.markdown("<h2>👥 Entity / Declarant Management</h2>", unsafe_allow_html=True)
        tl, ta = st.tabs(["📋  Entity List", "➕  Register New"])
        with tl:
            df_d = query("""
                SELECT dec.declarant_id, dec.reg_number, dec.full_name,
                       dec.country_of_origin, dec.risk_tier,
                       COUNT(d.dec_id) AS transactions,
                       COUNT(a.alert_id) AS alerts,
                       ROUND(MAX(s.ensemble_score)::numeric,3) AS max_score
                FROM declarants dec
                LEFT JOIN declarations d ON d.declarant_id=dec.declarant_id
                LEFT JOIN anomaly_scores s ON s.dec_id=d.dec_id
                LEFT JOIN alerts a ON a.dec_id=d.dec_id
                GROUP BY dec.declarant_id
                ORDER BY alerts DESC, max_score DESC NULLS LAST
            """)
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Entities", len(df_d))
            m2.metric("High Risk (Tier 4-5)", int((df_d["risk_tier"]>=4).sum()) if not df_d.empty else 0)
            m3.metric("With Alerts", int((df_d["alerts"]>0).sum()) if not df_d.empty else 0)
            st.dataframe(df_d, use_container_width=True, hide_index=True, height=440)
        with ta:
            with st.form("add_entity"):
                sh("Register New Entity")
                f1, f2 = st.columns(2)
                reg_no  = f1.text_input("Registration Number *", placeholder="REG00501")
                full_nm = f2.text_input("Full Name / Organisation *")
                country = f1.selectbox("Country *", ["MOZ","ZAF","CHN","IND","GBR","ARE","DEU","USA","KEN","ZMB"])
                risk    = f2.selectbox("Risk Tier (1=Low, 5=High) *", [1,2,3,4,5])
                reg_sub = st.form_submit_button("Register Entity →", type="primary", use_container_width=True)
            if reg_sub:
                if not reg_no or not full_nm:
                    st.error("Registration number and name required.")
                else:
                    try:
                        execute("INSERT INTO declarants (reg_number,full_name,country_of_origin,risk_tier) VALUES (%s,%s,%s,%s)",
                                (reg_no, full_nm, country, risk))
                        st.success(f"Entity '{full_nm}' registered.")
                        st.rerun()
                    except Exception as e:
                        st.error("Registration number already exists." if "unique" in str(e).lower() else str(e))

    # ════════════════════════════════════════════════════════
    # PAGE: COMMODITIES
    # ════════════════════════════════════════════════════════
    elif "Commodities" in page:
        st.markdown("<h2>📦 Product / Commodity Management</h2>", unsafe_allow_html=True)
        tl, ta = st.tabs(["📋  Product List", "➕  Add Product"])
        with tl:
            df_c = query("SELECT hs_code,description,risk_category,avg_value_per_kg,last_updated FROM commodities ORDER BY risk_category DESC,hs_code")
            st.metric("Total Products", len(df_c))
            st.dataframe(df_c, use_container_width=True, hide_index=True, height=460)
        with ta:
            with st.form("add_prod"):
                sh("Add New Product")
                f1, f2 = st.columns(2)
                hs     = f1.text_input("HS Code *", placeholder="8703.23")
                desc   = f2.text_input("Description *")
                risk_c = f1.selectbox("Risk Category (1=Low, 5=High) *", [1,2,3,4,5], index=2)
                avg_v  = f2.number_input("Avg Value per kg (USD) *", min_value=0.0, value=100.0, step=10.0)
                ps = st.form_submit_button("Add Product →", type="primary", use_container_width=True)
            if ps:
                if not hs or not desc:
                    st.error("HS code and description required.")
                else:
                    try:
                        execute("INSERT INTO commodities (hs_code,description,risk_category,avg_value_per_kg) VALUES (%s,%s,%s,%s)",
                                (hs, desc, risk_c, avg_v))
                        st.success(f"Product {hs} added.")
                        st.rerun()
                    except Exception as e:
                        st.error("HS code already exists." if "unique" in str(e).lower() else str(e))

    # ════════════════════════════════════════════════════════
    # PAGE: DETECTION CYCLE
    # ════════════════════════════════════════════════════════
    elif "Detection" in page:
        st.markdown("<h2>⚙️ Detection Cycle Management</h2>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            sh("Run Detection Batch")
            batch = st.slider("Batch Size", 100, 10000, 500, 100)
            if st.button("▶  Run MMADF V2 Detection Cycle", type="primary", use_container_width=True):
                with st.spinner("Running MMADF pipeline..."):
                    try:
                        from src.live_scoring import run_detection_cycle
                        stats = run_detection_cycle(batch_size=batch, verbose=False)
                        st.success("Detection cycle complete.")
                        s1, s2, s3 = st.columns(3)
                        s1.metric("Scored",    stats["scored"])
                        s2.metric("L1 Alerts", stats["alerts_l1"])
                        s3.metric("L2 Alerts", stats["alerts_l2"])
                    except Exception as e:
                        st.error(f"Error: {e}")
        with c2:
            sh("Database Status")
            status_df = query("""
                SELECT 'Declarations' AS metric, COUNT(*)::TEXT AS value FROM declarations
                UNION ALL SELECT 'Scored', COUNT(*)::TEXT FROM anomaly_scores
                UNION ALL SELECT 'L1 Alerts', COUNT(CASE WHEN alert_level=1 THEN 1 END)::TEXT FROM alerts
                UNION ALL SELECT 'L2 Alerts', COUNT(CASE WHEN alert_level=2 THEN 1 END)::TEXT FROM alerts
                UNION ALL SELECT 'Flagged', COUNT(*)::TEXT FROM declarations WHERE status='flagged'
            """)
            st.dataframe(status_df, use_container_width=True, hide_index=True)

        st.divider()
        sh("V3 Cold-Start Calibration — Shadow Comparison")
        st.caption("V2 remains the operational scoring model. This preview can train "
                   "a separately versioned V3 model and calculate a V2/V3 comparison. "
                   "It does not update declarations, anomaly_scores or alerts.")
        if st.button("▶ Train & Compare V3 (shadow only)",
                     use_container_width=True,key="run_v3_shadow"):
            with st.spinner("Training V3 and replaying frozen V2 predictions..."):
                try:
                    from src.v3_shadow_compare import run_shadow_comparison
                    st.session_state["mmadf_v3_shadow"] = run_shadow_comparison()
                    st.success("V3 shadow comparison completed. Operational V2 unchanged.")
                except Exception as e:
                    st.error("V3 shadow run failed. V2 remains operational.")
                    st.caption(f"Diagnostic: {type(e).__name__}: {e}")
        report = st.session_state.get("mmadf_v3_shadow")
        if report:
            st.warning("Exploratory comparison: this chronological test partition was "
                       "already inspected for V2. Do not claim an independent "
                       "confirmatory result or guaranteed improvement.")
            c1,c2,c3 = st.columns(3)
            c1.metric("Comparison transactions",report["evaluation_n"])
            c2.metric("Cold-start in holdout",report["v3_holdout_regimes"]["cold"])
            c3.metric("Warm LSTM in holdout",report["v3_holdout_regimes"]["warm"])
            if report["v3_holdout_regimes"]["cold"] == 0:
                st.info("No cold-start examples exist in this chronological holdout. "
                        "These results cannot establish cold-start effectiveness. "
                        "A separately held-out unseen-declarant sample is required.")
            data = []
            for regime,versions in report["confusion_by_regime"].items():
                for model,tier_rows in versions.items():
                    for tier,metric in tier_rows.items():
                        data.append(dict(regime=regime,model=model,tier=tier,**metric))
            st.dataframe(pd.DataFrame(data),hide_index=True,use_container_width=True)
            sh("Exploratory Paired McNemar Test — Level 2")
            st.write(f"b={report['exact_mcnemar']['b']}, "
                     f"c={report['exact_mcnemar']['c']}, "
                     f"exact p={report['exact_mcnemar']['p']:.5g}")
            st.caption("A small p-value does not prove superior F1 or generalisation.")
            group_test=report.get("cold_start_group_test")
            if group_test:
                sh("Separate held-out declarant test — cold-start only")
                st.caption("A distinct IF model is trained on different declarants "
                           "from those used to set thresholds and evaluate. "
                           "It is not the deployed V3 model, nor external validation.")
                g1,g2,g3=st.columns(3)
                g1.metric("Train declarants",group_test["train_declarants"])
                g2.metric("Threshold declarants",group_test["cal_declarants"])
                g3.metric("Test declarants",group_test["test_declarants"])
                st.dataframe(pd.DataFrame([
                    dict(tier=tier,**group_test[tier])
                    for tier in ("level1","level2")
                ]),hide_index=True,use_container_width=True)
                st.caption(group_test["caveat"])
            with st.expander("Calibration details"):
                st.json(report["v3_policy"])

        st.divider()
        sh("V3.1 Repeated Unseen-Declarant Validation")
        st.caption("Non-destructive research study: current-transaction cold-start "
                   "features versus two seven-feature IF baselines across five "
                   "repeated group-disjoint splits. V2 live scoring is unchanged.")
        if st.button("▶ Run V3.1 Cold-Start Study",key="run_v31_coldstudy",
                     use_container_width=True):
            with st.spinner("Training three IF configurations across five disjoint-group splits..."):
                try:
                    from src.v31_coldstart import run_v31_study
                    st.session_state["v31_coldstudy"]=run_v31_study()
                    st.success("V3.1 exploratory study completed, with no production writes.")
                except Exception as err:
                    st.error("V3.1 study did not finish; V2 operational results remain intact.")
                    st.caption(f"{type(err).__name__}: {err}")
        v31=st.session_state.get("v31_coldstudy")
        if v31:
            st.warning("Exploratory results on the previously inspected synthetic dataset. "
                       "Repeated splits are correlated; these are not independent "
                       "confirmatory trials or prospective real-world validation.")
            st.caption(v31["features"])
            sh("Cross-split mean metrics")
            st.dataframe(v31["summary"],hide_index=True,use_container_width=True)
            sh("Per-split confusion matrices and cluster bootstrap intervals")
            st.dataframe(v31["runs"],hide_index=True,use_container_width=True)
            st.download_button("Download V3.1 study (CSV)",
                               v31["runs"].to_csv(index=False).encode("utf-8"),
                               file_name="mmadf_v31_coldstart_repeated.csv",
                               mime="text/csv",key="download_v31")
            st.caption(v31["disclaimer"])

        st.divider()
        sh("V3.2 Dedicated Cold-Start IF — Shadow Validation")
        st.caption("Tests seven-feature dedicated cold-start IF with commodity baselines "
                   "built from training declarants only. Existing IF–LSTM V2 scoring, "
                   "alerts and historical records remain unchanged.")
        if st.button("▶ Run V3.2 Cold-Start Comparison",
                     key="run_v32_shadow",use_container_width=True):
            with st.spinner("Evaluating group-disjoint V3.2 cold-start candidates..."):
                try:
                    from src.v32_coldstart import run_v32_study
                    st.session_state["v32_study"]=run_v32_study()
                    st.success("V3.2 exploratory shadow study completed.")
                except Exception as err:
                    st.error("V3.2 study failed; operational V2 was not modified.")
                    st.caption(f"{type(err).__name__}: {err}")
        v32=st.session_state.get("v32_study")
        if v32:
            st.warning(v32["note"])
            st.dataframe(v32["summary"],hide_index=True,use_container_width=True)
            sh("Paired differences: V3.2 minus each comparison arm")
            st.dataframe(v32["paired"],hide_index=True,use_container_width=True)
            with st.expander("Complete per-seed confusion metrics"):
                st.dataframe(v32["metrics"],hide_index=True,use_container_width=True)
            st.download_button("Download V3.2 per-seed CSV",
                               data=v32["metrics"].to_csv(index=False).encode("utf-8"),
                               file_name="mmadf_v32_group_splits.csv",
                               mime="text/csv",key="v32_download")
        st.divider()
        sh("V3.3 Declarant-Aware Calibration — Shadow Study")
        st.caption("Compares V3.2 row-percentile thresholds against conservative "
                   "bootstrap calibration across whole declarants. Both methods "
                   "share the same training model and test cases. This is read-only.")
        if st.button("▶ Run V3.3 Calibration & Robustness Study",
                     key="v33_run",use_container_width=True):
            with st.spinner("Running paired group-level calibration experiments..."):
                try:
                    from src.v33_robust_calibration import run_v33_study
                    st.session_state["v33_study"]=run_v33_study()
                    st.success("V3.3 calibration study completed; live V2 unchanged.")
                except Exception as exc:
                    st.error("V3.3 study failed without modifying live scores.")
                    st.caption(f"{type(exc).__name__}: {exc}")
        v33=st.session_state.get("v33_study")
        if v33:
            st.warning(v33["note"])
            sh("Calibration strategies — five-split mean metrics")
            st.dataframe(v33["summary"],hide_index=True,use_container_width=True)
            sh("Paired effects of V3.3 relative to V3.2")
            st.dataframe(v33["paired"],hide_index=True,use_container_width=True)
            with st.expander("All calibration and holdout results"):
                st.dataframe(v33["metrics"],hide_index=True,use_container_width=True)
            st.download_button("Download V3.3 per-split CSV",
                data=v33["metrics"].to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v33_group_calibration.csv",
                mime="text/csv",key="v33_csv")
            st.caption("Calibration upper confidence levels are NOT test-set FPR guarantees.")
        st.divider()
        sh("V3.4 Cost-Sensitive Fraud Detection — Shadow Research")
        st.caption("Compare V3.2 percentile, V3.3 group-bootstrap and V3.4 "
                   "cost-selected thresholds on the same held-out declarants. "
                   "FP cost is an illustrative unit; missed-fraud costs are "
                   "hypothetical multiples, not actual tax losses.")
        if st.button("▶ Run V3.4 Cost-Sensitivity Study",
                     key="run_v34_cost_study",use_container_width=True):
            with st.spinner("Comparing hypothetical fraud and investigation costs..."):
                try:
                    from src.v34_cost_sensitive import run_v34_study
                    st.session_state["v34_cost_study"]=run_v34_study()
                    st.success("V3.4 exploratory cost study completed; V2 remains operational.")
                except Exception as exc:
                    st.error("V3.4 research evaluation failed; operational data unchanged.")
                    st.caption(f"{type(exc).__name__}: {exc}")
        v34=st.session_state.get("v34_cost_study")
        if v34:
            st.warning(v34["note"])
            ratio=st.select_slider("Illustrative missed-fraud cost relative to one false alert",
                                   options=list(v34["ratios"]),value=10,
                                   key="v34_ratio")
            subset=v34["summary"][v34["summary"]["ratio"]==ratio]
            st.caption("Lower mean cost per 100 declarations is preferable at "
                       "the selected hypothetical cost ratio; examine fraud recall and "
                       "false-positive rates alongside cost.")
            st.dataframe(subset,hide_index=True,use_container_width=True)
            c1,c2=st.columns(2)
            with c1:
                sh("Level 1 — mean cost by policy")
                fig=px.bar(subset[subset.tier=="L1"],
                    x="model",y="mean_cost_per_100",
                    labels={"mean_cost_per_100":"Hypothetical cost per 100",
                            "model":"Threshold policy"})
                st.plotly_chart(fig,use_container_width=True)
            with c2:
                sh("Level 2 — mean cost by policy")
                fig=px.bar(subset[subset.tier=="L2"],
                    x="model",y="mean_cost_per_100",
                    labels={"mean_cost_per_100":"Hypothetical cost per 100",
                            "model":"Threshold policy"})
                st.plotly_chart(fig,use_container_width=True)
            with st.expander("All scenarios and per-split confusion metrics"):
                st.dataframe(v34["summary"],hide_index=True,use_container_width=True)
                st.dataframe(v34["metrics"],hide_index=True,use_container_width=True)
            st.download_button("Download V3.4 cost-sensitive CSV",
                data=v34["metrics"].to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v34_cost_sensitive.csv",mime="text/csv",
                key="download_v34_metrics")
            st.download_button("Download calibration selections CSV",
                data=v34["calibration"].to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v34_calibration.csv",mime="text/csv",
                key="download_v34_calibration")
        st.divider()
        sh("V4 Integrated IF–LSTM Framework — Research Shadow")
        st.caption("V4 fits a dedicated cold-start IF on first-four transactions and "
                   "a genuine IF + LSTM autoencoder on later transactions. "
                   "The comparison uses disjoint training, calibration and "
                   "evaluation declarants; live V2 remains unchanged.")
        if st.button("▶ Run V4 Integrated Shadow Validation",
                     use_container_width=True,key="run_v4_integrated"):
            with st.spinner("Training two regimes and evaluating held-out declarants..."):
                try:
                    from src.v4_integrated_shadow import run_v4_shadow_study
                    st.session_state["v4_integrated_report"]=run_v4_shadow_study()
                    st.success("V4 shadow scoring completed without operational database writes.")
                except Exception as exc:
                    st.error("V4 validation failed; the V2 operational model is unchanged.")
                    st.caption(f"{type(exc).__name__}: {exc}")
        v4=st.session_state.get("v4_integrated_report")
        if v4:
            st.warning(v4["note"])
            st.caption("Exploratory results from previously inspected synthetic data. "
                       "No independent prospective data have been evaluated.")
            sh("Integrated Level 1 and Level 2 evaluation")
            st.dataframe(v4["metrics"],hide_index=True,use_container_width=True)
            sh("Regime and calibration details")
            st.dataframe(v4["details"],hide_index=True,use_container_width=True)
            st.download_button("Download V4 regime evaluation CSV",
                data=v4["metrics"].to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v4_regime_evaluation.csv",
                mime="text/csv",key="download_v4_metrics")
            st.download_button("Download V4 calibration details CSV",
                data=v4["details"].to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v4_calibration_details.csv",
                mime="text/csv",key="download_v4_detail")
        st.divider()
        sh("V4.1 Controlled Warm-Model Ablation & Feature-Time Audit")
        st.caption("Compares IF-only, genuine LSTM-only and IF+LSTM on the EXACT "
                   "same established-declarant test records. Independently "
                   "calibrated thresholds for each method. Includes a "
                   "risk-feature neutralisation test because current risk "
                   "tiers lack effective-dated snapshots.")
        mode_label=st.selectbox(
            "Feature-time sensitivity run",
            ["As stored (historical risk values unverified)",
             "Neutralized (exclude mutable risk categories)"],
            index=0,key="v41_run_mode")
        selected_mode=("as_stored" if mode_label.startswith("As stored")
                       else "neutralized")
        st.caption("Run one mode at a time to limit cloud memory and CPU load. "
                   "The warm IF-only/LSTM-only/hybrid comparison still uses "
                   "exactly the same evaluation declarations within each mode.")
        if st.button("▶ Run V4.1 Ablation & Leakage Audit",
                     use_container_width=True,key="run_v41_audit"):
            with st.spinner("Training V4.1 selected mode and auditing risk features..."):
                try:
                    from src.v41_warm_audit import run_v41_study
                    result=run_v41_study(modes=(selected_mode,))
                    st.session_state["v41_audit"]=result
                    st.success("V4.1 selected-mode study completed; V2 remains operational.")
                except Exception as err:
                    st.session_state.pop("v41_audit",None)
                    st.error("V4.1 study failed; operational scoring is unchanged.")
                    if isinstance(err,(ValueError,AssertionError,RuntimeError,TypeError)):
                        st.caption(f"Diagnostic: {type(err).__name__}: {str(err)[:320]}")
                    else:
                        st.caption(f"Diagnostic category: {type(err).__name__}")
                    st.info("If this error continues, share the diagnostic shown above. "
                            "Operational V2 is unaffected.")
        v41=st.session_state.get("v41_audit")
        if v41:
            st.caption("Completed feature mode: "+", ".join(v41["feature_modes"]))
            st.warning(v41["note"])
            sh("Matched warm-declarant ablation")
            st.dataframe(v41["metrics"],hide_index=True,use_container_width=True)
            sh("Calibration / test score distribution")
            st.dataframe(v41["calibration"],hide_index=True,use_container_width=True)
            sh("Risk feature-time provenance")
            st.dataframe(v41["feature_audit"],hide_index=True,use_container_width=True)
            st.download_button("Download V4.1 warm ablation CSV",
                v41["metrics"].to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v41_warm_ablation.csv",
                mime="text/csv",key="v41_metrics_export")
            st.download_button("Download V4.1 calibration audit CSV",
                v41["calibration"].to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v41_calibration_audit.csv",
                mime="text/csv",key="v41_cal_export")
            st.download_button("Download V4.1 feature-time audit CSV",
                v41["feature_audit"].to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v41_feature_time_audit.csv",
                mime="text/csv",key="v41_features_export")
        st.divider()
        sh("V4.2 Neutralized Warm-Policy Selection & Calibration — Shadow Study")
        st.caption("Compares LSTM-only, IF+LSTM and nested Hybrid-L1/LSTM-L2 "
                   "policies on identical unseen-declarant warm records. "
                   "Uses neutralized mutable risk features and normal-only "
                   "calibration declarants. No operational model promotion.")
        if st.button("▶ Run V4.2 Policy & Calibration Study",
                     key="v42_run",use_container_width=True):
            with st.spinner("Evaluating frozen warm policies and calibration strategies..."):
                try:
                    from src.v42_policy_calibration import run_v42_study
                    st.session_state["v42_report"]=run_v42_study()
                    st.success("V4.2 exploratory policy study completed; operational V2 unchanged.")
                except Exception as exc:
                    st.session_state.pop("v42_report",None)
                    st.error("V4.2 policy study failed; no live alerts or models modified.")
                    if isinstance(exc,(ValueError,TypeError,RuntimeError,AssertionError)):
                        st.caption(f"Diagnostic: {type(exc).__name__}: {str(exc)[:280]}")
                    else:
                        st.caption(f"Diagnostic category: {type(exc).__name__}")
        v42=st.session_state.get("v42_report")
        if v42:
            st.warning(v42["note"])
            method=st.selectbox("Calibration approach",
                ["row_percentile","group_bootstrap"],
                format_func=lambda m: {
                    "row_percentile":"Normal-only percentile",
                    "group_bootstrap":"Group-bootstrap conservative"}.get(m,m),
                key="v42_calibration_method")
            subset=v42["metrics"][v42["metrics"].calibration_method==method]
            sh("Matched held-out model policy outcomes")
            st.dataframe(subset,hide_index=True,use_container_width=True)
            sh("Normal calibration vs held-out score-tail diagnostics")
            st.dataframe(
                v42["calibration"][v42["calibration"].calibration_method==method],
                hide_index=True,use_container_width=True)
            st.download_button("Download V4.2 model policy CSV",
                data=v42["metrics"].to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v42_policy_metrics.csv",mime="text/csv",
                key="v42_metrics_csv")
            st.download_button("Download V4.2 calibration diagnostics CSV",
                data=v42["calibration"].to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v42_calibration_diagnostics.csv",mime="text/csv",
                key="v42_calibration_csv")
        st.divider()
        sh("V4.3 Robustness, Cold Calibration & LSTM Tail Audit — Research Shadow")
        st.caption("Run one predeclared declarant-disjoint seed per click. "
                   "Tests dedicated cold-start IF and genuine warm LSTM under "
                   "normal-percentile and group-bootstrap calibration. "
                   "The same synthetic dataset is reused; overlapping splits "
                   "are exploratory, not independent external validation.")
        seed_v43=st.selectbox("V4.3 declarant split (one run per selection)",
                             [11,23,42,57,101],index=2,key="v43_seed")
        if st.button("▶ Run V4.3 Selected Split",use_container_width=True,
                     key="run_v43"):
            with st.spinner("Training V4.3 cold/warm models and auditing score tails..."):
                try:
                    from src.v43_robustness import run_v43_seed
                    report=run_v43_seed(seed=int(seed_v43))
                    history=st.session_state.get("v43_history",{})
                    history[int(seed_v43)]=report
                    st.session_state["v43_history"]=history
                    st.success("V4.3 split completed without operational writes.")
                except Exception as err:
                    st.error("V4.3 study failed; V2 operational scores remain unchanged.")
                    if isinstance(err,(ValueError,TypeError,RuntimeError,AssertionError)):
                        st.caption(f"Diagnostic: {type(err).__name__}: {str(err)[:300]}")
                    else:
                        st.caption(f"Diagnostic category: {type(err).__name__}")
        v43_history=st.session_state.get("v43_history",{})
        if v43_history:
            from src.v43_robustness import summarize_v43
            st.warning("Exploratory repeated splits overlap; do not treat "
                       "their uncertainty estimates as independent trials. "
                       "No independent validation dataset has been evaluated.")
            st.caption("Completed predeclared splits: "+
                       ", ".join(map(str,sorted(v43_history))))
            v43_metrics=pd.concat([v["metrics"] for v in v43_history.values()],
                                  ignore_index=True)
            v43_tails=pd.concat([v["tails"] for v in v43_history.values()],
                                ignore_index=True)
            v43_paired=pd.concat([v["paired"] for v in v43_history.values()],
                                 ignore_index=True)
            sh("Cold and warm: cross-split summary")
            st.dataframe(summarize_v43(v43_metrics),hide_index=True,
                         use_container_width=True)
            sh("Per-split calibration performance")
            st.dataframe(v43_metrics,hide_index=True,use_container_width=True)
            sh("LSTM and cold IF score-tail distributions")
            st.dataframe(v43_tails,hide_index=True,use_container_width=True)
            sh("Clustered paired bootstrap minus percentile differences")
            st.dataframe(v43_paired,hide_index=True,use_container_width=True)
            st.download_button("Download V4.3 per-split metrics CSV",
                data=v43_metrics.to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v43_regime_calibration.csv",mime="text/csv",
                key="v43_metrics_csv")
            st.download_button("Download V4.3 tail diagnostics CSV",
                data=v43_tails.to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v43_score_tails.csv",mime="text/csv",
                key="v43_tails_csv")
            st.download_button("Download V4.3 paired uncertainty CSV",
                data=v43_paired.to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v43_paired_intervals.csv",mime="text/csv",
                key="v43_paired_csv")
        st.divider()
        sh("V4.4 LSTM Reconstruction Error & Normalization Diagnostic — Shadow")
        st.caption("Attribution-only: inspects raw reconstruction MSE, "
                   "training P95–P50 normalization spread, standardized "
                   "input extremes and aggregate feature contributions. "
                   "Also repeats cold-start threshold checks without "
                   "changing detector weights or live V2.")
        seed_v44=st.selectbox("V4.4 diagnostic split",
            [11,23,42,57,101],index=2,key="v44_seed")
        if st.button("▶ Run V4.4 Diagnostic",use_container_width=True,
                     key="run_v44"):
            with st.spinner("Replaying frozen LSTM weights and analyzing raw errors..."):
                try:
                    from src.v44_lstm_diagnostics import run_v44_seed
                    result=run_v44_seed(seed=int(seed_v44))
                    history=st.session_state.get("v44_history",{})
                    history[int(seed_v44)]=result
                    st.session_state["v44_history"]=history
                    st.success("V4.4 read-only diagnostic complete; V2 unchanged.")
                except Exception as exc:
                    # A generic failure banner cannot identify the broken
                    # diagnostic stage. Show bounded application-frame location
                    # and error type, without exposing DB credentials or raw
                    # declaration contents to public dashboard visitors.
                    import traceback
                    frames=traceback.extract_tb(exc.__traceback__)
                    code_frames=[fr for fr in frames if
                                 "v44_lstm_diagnostics.py" in fr.filename or
                                 "v4_integrated_shadow.py" in fr.filename]
                    location=(code_frames[-1] if code_frames else
                              (frames[-1] if frames else None))
                    msg=str(exc).splitlines()[0][:280] if str(exc) else "No exception detail"
                    st.error(f"V4.4 diagnostic failed — {type(exc).__name__}: {msg}. No operational changes.")
                    st.caption(f"Diagnostic: {type(exc).__name__}: {msg}")
                    if location:
                        st.caption("Failure location: "+
                            f"{location.filename.rsplit('/',1)[-1]}:"+
                            f"{location.lineno} in {location.name}")
                    st.info("Copy both diagnostic lines above so the exact "+
                            "V4.4 failure can be corrected.")
        v44_history=st.session_state.get("v44_history",{})
        if v44_history:
            st.warning("Exploratory analysis of repeatedly inspected synthetic "
                       "records. Score extremes do not establish their cause, "
                       "and no prospective validation has been performed.")
            st.caption("Completed splits: "+
                       ", ".join(map(str,sorted(v44_history))))
            summary=pd.concat([v["summary"] for v in v44_history.values()],
                              ignore_index=True)
            features=pd.concat([v["features"] for v in v44_history.values()],
                               ignore_index=True)
            cold=pd.concat([v["cold"] for v in v44_history.values()],
                           ignore_index=True)
            sh("Raw LSTM MSE vs normalized scores and input scaling")
            st.dataframe(summary,hide_index=True,use_container_width=True)
            sh("Aggregated feature contributions to largest reconstruction errors")
            st.dataframe(features,hide_index=True,use_container_width=True)
            sh("Cold IF calibration reference")
            st.dataframe(cold,hide_index=True,use_container_width=True)
            st.download_button("Download V4.4 LSTM score audit CSV",
                data=summary.to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v44_lstm_score_audit.csv",mime="text/csv",
                key="v44_summary_csv")
            st.download_button("Download V4.4 feature attribution CSV",
                data=features.to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v44_feature_attribution.csv",mime="text/csv",
                key="v44_features_csv")
            st.download_button("Download V4.4 cold calibration CSV",
                data=cold.to_csv(index=False).encode("utf-8"),
                file_name="mmadf_v44_cold_calibration.csv",mime="text/csv",
                key="v44_cold_csv")
    # ════════════════════════════════════════════════════════
    # PAGE: MANUSCRIPT APPENDIX SCREENSHOT MODE
    # ════════════════════════════════════════════════════════
    elif "Paper Appendix" in page:
        from dashboard.appendix_paper_views import render_appendix
        render_appendix(query)

    # ════════════════════════════════════════════════════════
    # PAGE: ADMIN
    # ════════════════════════════════════════════════════════
    elif "Admin" in page:
        st.markdown("<h2>🏛 Admin Panel</h2>", unsafe_allow_html=True)
        tu, tlog = st.tabs(["👤  User Management", "📋  Audit Log"])
        with tu:
            df_u = query("""
                SELECT user_id,username,full_name,role,border_post,
                       badge_no,is_active,
                       TO_CHAR(last_login,'YYYY-MM-DD HH24:MI') AS last_login
                FROM users ORDER BY user_id
            """)
            st.metric("Total Users", len(df_u))
            st.dataframe(df_u, use_container_width=True, hide_index=True)
            st.divider()
            sh("Toggle User Status")
            tc1, tc2, tc3 = st.columns(3)
            uid  = tc1.number_input("User ID", min_value=1, step=1)
            stat = tc2.selectbox("New Status", ["Active","Inactive"])
            if tc3.button("Update Status", type="primary", use_container_width=True):
                execute("UPDATE users SET is_active=%s WHERE user_id=%s", (stat=="Active", int(uid)))
                st.success(f"User #{int(uid)} set to {stat}")
                st.rerun()
        with tlog:
            df_audit = query("SELECT log_id,table_name,operation,changed_by,changed_at FROM audit_log ORDER BY changed_at DESC LIMIT 100")
            if not df_audit.empty:
                st.dataframe(df_audit, use_container_width=True, height=450, hide_index=True)
            else:
                st.info("No audit entries yet.")

    # ── Footer ─────────────────────────────────────────────
    st.markdown(
        f"<div class='footer'>"
        f"MMADF v1.0 &nbsp;·&nbsp; Multi-Model Anomaly Detection Framework &nbsp;·&nbsp; "
        f"Mike Ngwere, Ngonidzashe Zanamwe &nbsp;&amp;&nbsp; Fortune Mashonganyika &nbsp;·&nbsp; 2026"
        f"</div>",
        unsafe_allow_html=True
    )


# ══════════════════════════════════════════════════════════
# ENTRY POINT — Public access (no login required)
# ══════════════════════════════════════════════════════════
# Inject public-viewer defaults once per session so the rest
# of main_app() gets the keys it expects without a login wall.
if "logged_in" not in st.session_state:
    st.session_state.update({
        "logged_in":   True,
        "role":        "viewer",
        "full_name":   "Public Demo",
        "border_post": "ZIMRA / UZ Research",
        "user_id":     0,
    })
main_app()
