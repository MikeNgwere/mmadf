"""MMADF V2 operational IF-LSTM ensemble; no legacy bounded score formula.

All live submissions and batches share a single fitted model, normalisation,
fusion and calibrated thresholds in src.live_scoring.
"""
import numpy as np
import pandas as pd
import psycopg2
from src.config import DB_CONFIG, FEATURES
from src.live_scoring import (
    run_detection_cycle,load_or_fit,MODEL_VERSION,_fraud_rule
)


def classify_fraud_type(feature_vec):
    return _fraud_rule([float(feature_vec.get(k,0)) for k in FEATURES])


def compute_ensemble(if_score,lstm_score):
    """Both inputs must be V2 normalised, unbounded anomaly scores."""
    w=float(load_or_fit()["if_weight"])
    if lstm_score is None or not np.isfinite(lstm_score):
        return float(if_score)
    return float(w*if_score+(1-w)*lstm_score)


def compute_shap(feature_vec,if_model,if_scaler):
    """Optional IF component explanation; not hybrid/LSTM SHAP."""
    try:
        import shap
        x=np.array([[float(feature_vec[k]) for k in FEATURES]])
        contributions=shap.TreeExplainer(if_model).shap_values(if_scaler.transform(x))[0]
        return dict(zip(FEATURES,[float(v) for v in contributions]))
    except Exception:
        return {"explanation_scope":"IF component only; SHAP unavailable"}


def evaluate_full():
    """Descriptive metrics on V2 labelled operational records ONLY.

    These include training/calibration examples and are NOT held-out evidence.
    """
    with psycopg2.connect(**DB_CONFIG) as conn:
        df=pd.read_sql_query("""
            SELECT d.is_fraud_confirmed,s.ensemble_score
            FROM anomaly_scores s JOIN declarations d USING(dec_id)
            WHERE s.model_version=%s AND d.is_fraud_confirmed IS NOT NULL
        """,conn,params=(MODEL_VERSION,))
    if df.empty:
        return {"warning":"No labelled V2 operational scores"}
    y=df.is_fraud_confirmed.astype(bool).to_numpy()
    s=df.ensemble_score.to_numpy(dtype=float)
    a=load_or_fit()
    out={}
    for label,tau in [("level1",a["tau1"]),("level2",a["tau2"])]:
        p=s>tau
        tp=int((p & y).sum());fp=int((p & ~y).sum())
        tn=int((~p & ~y).sum());fn=int((~p & y).sum())
        out[label]=dict(tp=tp,fp=fp,tn=tn,fn=fn,
             precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),
             f1=2*tp/max(2*tp+fp+fn,1),fpr=fp/max(fp+tn,1),
             scope="in_sample_operational")
    return out


def show_top_alerts(level=2,n=10):
    with psycopg2.connect(**DB_CONFIG) as conn:
        return pd.read_sql_query("""
            SELECT a.alert_id,d.dec_id,s.ensemble_score,a.alert_level
            FROM alerts a
            JOIN anomaly_scores s USING(score_id)
            JOIN declarations d USING(dec_id)
            WHERE a.alert_level=%s AND s.model_version=%s
            ORDER BY s.ensemble_score DESC LIMIT %s
        """,conn,params=(int(level),MODEL_VERSION,int(n)))


if __name__=="__main__":
    print(run_detection_cycle(batch_size=500))
