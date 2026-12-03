"""Read-only paper appendix screens for MMADF ZCICT 2026.

Every displayed observation is sourced from versioned operational V2 tables.
Never write to production; do not mislabel raw feature vectors as SHAP.
V4.3 research tables belong in the manuscript, not this V2 interface.
"""
from __future__ import annotations

import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

MODEL="mmadf-v2-lstm-2026"
BLUE="#2D6A9F"
RED="#B03A2E"
AMBER="#B7770D"
NAVY="#1A2E4A"
TEAL="#1A6B4A"
FEATURES=[
    "value_deviation_ratio","hs_risk_category","declarant_risk_tier",
    "submission_hour","freq_30d","freq_7d","days_since_last"
]
SCREENS=[
    "C1 — System monitoring overview",
    "C2 — Level 1 review queue",
    "C3 — Level 2 priority queue",
    "C4 — Per-alert feature transparency",
    "C5 — Seven-feature distributions",
]

def _table(query,sql,params=None):
    frame=query(sql,params)
    return frame if isinstance(frame,pd.DataFrame) else pd.DataFrame()

def _metadata(query):
    x=_table(query,"""SELECT metadata FROM public.mmadf_model_artifacts
                 WHERE model_version=%s ORDER BY created_at DESC LIMIT 1""",(MODEL,))
    if x.empty:
        return {}
    v=x.iloc[0]["metadata"]
    try:
        return json.loads(v) if isinstance(v,str) else (v or {})
    except (ValueError,TypeError):
        return {}

def _style(fig,height=330):
    fig.update_layout(height=height,paper_bgcolor="white",plot_bgcolor="white",
                      margin=dict(t=35,b=40,l=55,r=18),font=dict(size=12,color=NAVY))
    return fig

def _count(query,sql,params=None):
    frame=_table(query,sql,params)
    return int(frame.iloc[0,0]) if not frame.empty else 0

def _safe_json(d):
    if isinstance(d,dict):
        return d
    try:
        return json.loads(d) if isinstance(d,str) else {}
    except (ValueError,TypeError):
        return {}

def _alert_rows(query,level):
    return _table(query,"""
        SELECT a.alert_id, d.dec_id, d.declarant_id,
               d.hs_code, d.origin_country,
               d.declared_value_usd AS declared_usd,
               TO_CHAR(d.submission_time,'YYYY-MM-DD HH24:MI') AS submitted,
               ROUND(s.ensemble_score::numeric,5) AS score,
               ROUND(s.if_score::numeric,5) AS if_score,
               ROUND(COALESCE(s.lstm_score,0)::numeric,5) AS lstm_score,
               a.resolved, a.fraud_type_predicted AS alert_category,
               d.is_fraud_confirmed AS confirmed,
               s.feature_vector
        FROM alerts a
        JOIN anomaly_scores s ON s.score_id=a.score_id
        JOIN declarations d ON d.dec_id=a.dec_id
        WHERE a.alert_level=%s AND s.model_version=%s
        ORDER BY s.ensemble_score DESC LIMIT 300
    """,(int(level),MODEL))

def _explanation_columns(query):
    frame=_table(query,"""
        SELECT column_name FROM information_schema.columns
        WHERE table_schema='public' AND table_name='anomaly_scores'
          AND column_name IN ('shap_values','shap_json','shap_explanation')
    """)
    return frame.column_name.tolist() if "column_name" in frame else []

def render_appendix(query):
    st.markdown("## Paper Appendix — MMADF Prototype Screenshots")
    st.caption("AI-Driven Database Anomaly Detection for Fraud Prevention | "
               "ZCICT 2026 | Read-only screenshot mode")
    st.info("Screens C1–C5 display versioned operational V2 data where available. "
            "They illustrate prototype functionality, NOT the five-seed V4.3 "
            "evaluation and NOT independently validated enforcement performance.")
    selection=st.selectbox("Select the exact appendix figure to capture",
                           SCREENS,key="appendix_screen")
    meta=_metadata(query)
    st.caption("Data provenance: PostgreSQL/Supabase · "+MODEL+
               " · research demonstration only; no database writes.")
    if selection.startswith("C1"):
        st.subheader("C1. Operational Detection Monitoring")
        total=_count(query,"SELECT COUNT(*) FROM declarations")
        scored=_count(query,"SELECT COUNT(DISTINCT dec_id) FROM anomaly_scores WHERE model_version=%s",(MODEL,))
        l1=_count(query,"""SELECT COUNT(*) FROM alerts a JOIN anomaly_scores s
                ON s.score_id=a.score_id WHERE s.model_version=%s AND a.alert_level=1""",(MODEL,))
        l2=_count(query,"""SELECT COUNT(*) FROM alerts a JOIN anomaly_scores s
                ON s.score_id=a.score_id WHERE s.model_version=%s AND a.alert_level=2""",(MODEL,))
        k=st.columns(4)
        for c,lab,val in zip(k,["Declarations","V2 scored","Level 1 review","Level 2 priority"],
                             [total,scored,l1,l2]):
            c.metric(lab,f"{val:,}")
        trend=_table(query,"""
            SELECT DATE(d.submission_time) AS day,
                   COUNT(*) AS scored_count,
                   AVG(s.ensemble_score)::float AS mean_score
            FROM anomaly_scores s JOIN declarations d ON d.dec_id=s.dec_id
            WHERE s.model_version=%s
            GROUP BY DATE(d.submission_time) ORDER BY day
        """,(MODEL,))
        if not trend.empty:
            a,b=st.columns(2)
            with a:
                st.plotly_chart(_style(px.bar(trend,x="day",y="scored_count",
                    title="Scored declarations by submission date",
                    color_discrete_sequence=[BLUE])),use_container_width=True)
            with b:
                st.plotly_chart(_style(px.line(trend,x="day",y="mean_score",
                    markers=True,title="Mean V2 ensemble score by date",
                    color_discrete_sequence=[TEAL])),use_container_width=True)
        else:
            st.warning("No versioned V2 scoring rows are available.")
        st.caption("Counts are from stored versioned records, not a live-stream latency claim. "
                   "Level 1 and Level 2 counts are stored alert rows.")
    elif selection.startswith("C2") or selection.startswith("C3"):
        level=1 if selection.startswith("C2") else 2
        d=_alert_rows(query,level)
        st.subheader(("C2. Level 1 Investigator Review Queue" if level==1
                      else "C3. Level 2 Priority Review Queue"))
        st.caption("Priority level is a review/triage recommendation. "
                   "No autonomous enforcement is performed here.")
        if d.empty:
            st.warning("No versioned alerts available for this level. "
                       "The screen cannot truthfully display a populated queue.")
            return
        c=st.columns(4)
        c[0].metric("Alert records",len(d))
        c[1].metric("Unresolved",int((~d.resolved.fillna(False).astype(bool)).sum()))
        c[2].metric("Mean score",f"{pd.to_numeric(d.score).mean():.4f}")
        c[3].metric("Confirmed labelled",int(d.confirmed.fillna(False).astype(bool).sum()))
        left,right=st.columns([1,2])
        with left:
            fig=px.histogram(d,x="score",nbins=20,title="Operational alert-score distribution",
                 color_discrete_sequence=[AMBER if level==1 else RED])
            st.plotly_chart(_style(fig,310),use_container_width=True)
        with right:
            fields=["alert_id","dec_id","submitted","hs_code","declared_usd",
                    "score","alert_category","resolved","confirmed"]
            st.dataframe(d[fields],hide_index=True,use_container_width=True,height=310)
        if level==2:
            st.caption("Feature attribution must be independently verified. "
                       "Open C4 for the available feature transparency view.")
    elif selection.startswith("C4"):
        st.subheader("C4. Per-alert Feature Transparency")
        d=_alert_rows(query,2)
        if d.empty:
            st.warning("No Level 2 records with available feature vectors.")
            return
        d=d[d.feature_vector.notna()].copy()
        if d.empty:
            st.warning("Level 2 alerts have no stored feature vectors.")
            return
        labels=[f"Declaration {int(v)} — score {float(s):.4f}"
                for v,s in zip(d.dec_id,d.score)]
        choice=st.selectbox("Inspect stored Level 2 declaration",range(len(d)),
                            format_func=lambda i:labels[i],key="appendix_detail")
        current=d.iloc[choice]
        stored=_safe_json(current.feature_vector)
        available=[]
        for name in FEATURES:
            try:
                if name in stored and np.isfinite(float(stored[name])):
                    available.append({"feature":name,"stored_value":float(stored[name])})
            except (ValueError,TypeError):
                pass
        if not available:
            st.warning("This alert has no numerical stored features to inspect.")
            return
        columns=_explanation_columns(query)
        if columns:
            st.caption("An attribution-named database column exists, but its "
                       "provenance has not been verified. Stored feature values "
                       "below are NOT SHAP explanations.")
        else:
            st.warning("No verified SHAP attribution fields are present in "
                       "the anomaly_scores table. The chart below is a RAW "
                       "FEATURE PROFILE, not a SHAP contribution plot.")
        f=pd.DataFrame(available)
        a,b=st.columns([3,2])
        with a:
            fig=px.bar(f,x="stored_value",y="feature",orientation="h",
                title="Stored feature inputs (not attribution)",
                color_discrete_sequence=[BLUE])
            st.plotly_chart(_style(fig,380),use_container_width=True)
        with b:
            st.metric("Selected V2 anomaly score",f"{float(current.score):.5f}")
            st.metric("IF score",f"{float(current.if_score):.5f}")
            st.metric("Stored temporal score",f"{float(current.lstm_score):.5f}")
            st.dataframe(f,hide_index=True,use_container_width=True,height=240)
        st.caption("Raw features have different units and scales. Comparing bar "
                   "magnitudes does not establish model importance or SHAP attribution.")
    elif selection.startswith("C5"):
        st.subheader("C5. Seven-feature Profiles by Operational Alert Tier")
        d=_table(query,"""
            SELECT s.feature_vector, s.ensemble_score,
                   COALESCE(MAX(a.alert_level),0) AS alert_level
            FROM anomaly_scores s
            LEFT JOIN alerts a ON a.score_id=s.score_id
            WHERE s.model_version=%s AND s.feature_vector IS NOT NULL
            GROUP BY s.score_id,s.feature_vector,s.ensemble_score
            ORDER BY s.ensemble_score DESC LIMIT 2000
        """,(MODEL,))
        if d.empty:
            st.warning("No stored V2 feature vectors available for distribution plotting.")
            return
        series=[]
        for row in d.itertuples():
            stored=_safe_json(row.feature_vector)
            label={0:"Unflagged",1:"L1 review",2:"L2 priority"}.get(int(row.alert_level),"Other")
            out={"tier":label}
            for k in FEATURES:
                try:
                    out[k]=float(stored[k]) if k in stored else np.nan
                except (ValueError,TypeError):
                    out[k]=np.nan
            series.append(out)
        plot=pd.DataFrame(series)
        labels={"Unflagged":BLUE,"L1 review":AMBER,"L2 priority":RED}
        for start in range(0,len(FEATURES),3):
            cols=st.columns(min(3,len(FEATURES)-start))
            for c,feat in zip(cols,FEATURES[start:start+3]):
                with c:
                    if plot[feat].notna().sum()==0:
                        st.caption(feat+": not recorded");continue
                    fig=px.histogram(plot,x=feat,color="tier",barmode="overlay",
                        opacity=.65,nbins=20,color_discrete_map=labels,
                        title=feat)
                    st.plotly_chart(_style(fig,265),use_container_width=True)
        st.caption("Grouping uses stored V2 alert levels, not ground-truth normal "
                   "versus fraud labels. The two current risk-tier features may "
                   "lack historical point-in-time snapshots and were neutralized "
                   "in V4.x research experiments.")
        counts=plot.groupby("tier",as_index=False).size().rename(columns={"size":"records"})
        st.dataframe(counts,hide_index=True,use_container_width=True)
    st.divider()
    st.caption("Appendix screenshot source: MMADF PostgreSQL-integrated Streamlit "
               "prototype, operational V2 historical records. Research V4.3 "
               "outcomes are reported separately in the paper's tables.")
