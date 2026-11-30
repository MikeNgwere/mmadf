"""Side-by-side replay on previously inspected chronological test rows.

This does NOT overwrite or change the active MMADF V2 anomaly_scores or alerts.
The comparison is exploratory because V2's holdout has already been inspected.
"""
import io
import numpy as np
import psycopg2
import joblib
from scipy.stats import binomtest

from src.config import DB_CONFIG
from src.live_scoring_v3 import (
    preview_v3, _lstm_class, _lstm_errors, _norm_apply, _torch,
    causal_features,
)
from src.conditional_calibration import confusion


def _read_v2():
    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT artifact FROM public.mmadf_model_artifacts
                WHERE model_version = 'mmadf-v2-lstm-2026'
            """)
            found=cur.fetchone()
    if not found:
        raise RuntimeError("Cannot compare: the original frozen V2 artifact is missing")
    return joblib.load(io.BytesIO(bytes(found[0])))


def replay_v2(df, artifact):
    f,windows=causal_features(df)
    x=artifact["scaler"].transform(f)
    raw=-artifact["if_model"].score_samples(x)
    if_scores=_norm_apply(raw,artifact["if_quantiles"])
    model=_lstm_class()()
    model.load_state_dict(artifact["lstm_state"])
    errors=_lstm_errors(model,windows,x)
    temporal=_norm_apply(errors,artifact["temporal_quantiles"])
    valid=np.isfinite(temporal)
    weight=float(artifact["if_weight"])
    fused=np.where(valid,weight*if_scores+(1-weight)*np.where(valid,temporal,0.),if_scores)
    level=np.where(fused>artifact["tau2"],2,
                   np.where(fused>artifact["tau1"],1,0))
    return dict(score=fused,level=level,temporal_available=valid)


def run_shadow_comparison():
    v3,df,output=preview_v3()
    v2=_read_v2()
    result_v2=replay_v2(df,v2)
    n=len(df)
    # Strict temporal holdout rows. This set was already examined with V2;
    # hence V3 comparisons here cannot be used as fresh confirmation.
    chosen=np.arange(int(n*.80),n)
    labelled=df["is_fraud_confirmed"].iloc[chosen].notna().to_numpy()
    chosen=chosen[labelled]
    yy=df["is_fraud_confirmed"].iloc[chosen].astype(bool).to_numpy()
    regimes=output["scoring_regime"].to_numpy()
    result={}
    for regime in ("All","IF-only","IF+LSTM"):
        keep=chosen if regime=="All" else chosen[regimes[chosen]==regime]
        y=df["is_fraud_confirmed"].iloc[keep].astype(bool).to_numpy()
        result[regime]={}
        for version,level in (
            ("V2",result_v2["level"]),
            ("V3",output["alert_level"].to_numpy())):
            result[regime][version]={
                "level1":confusion(y,level[keep]>=1),
                "level2":confusion(y,level[keep]>=2),
            }
    lv2=result_v2["level"][chosen]>=2
    lv3=output["alert_level"].to_numpy()[chosen]>=2
    correct2=lv2==yy
    correct3=lv3==yy
    b=int((correct3 & ~correct2).sum())
    c=int((correct2 & ~correct3).sum())
    return dict(
        source="same frozen V2 holdout already inspected: exploratory ONLY",
        evaluation_n=len(chosen),
        v2_model_version="mmadf-v2-lstm-2026",
        v3_model_version=v3["version"],
        v3_cold_reference_count=v3["cold_reference_count"],
        v3_policy=v3["calibration_policy"],
        v3_holdout_regimes={
            "cold":int((regimes[chosen]=="IF-only").sum()),
            "warm":int((regimes[chosen]=="IF+LSTM").sum())},
        confusion_by_regime=result,
        exact_mcnemar=dict(b=b,c=c,
            p=float(binomtest(min(b,c),b+c,.5).pvalue) if b+c else 1.,
            interpretation="exploratory, NOT confirmatory significance")
    )
