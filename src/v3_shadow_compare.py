"""Side-by-side replay on previously inspected chronological test rows.

This does NOT overwrite or change the active MMADF V2 anomaly_scores or alerts.
The comparison is exploratory because V2's holdout has already been inspected.
"""
import io
import numpy as np
import psycopg2
import joblib
from scipy.stats import binomtest
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

from src.config import DB_CONFIG
from src.live_scoring_v3 import (
    preview_v3, _lstm_class, _lstm_errors, _norm_apply, _torch,
    causal_features, _normalizer,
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


def group_disjoint_cold_validation(df, seed=42):
    """Validate IF cold-start thresholds on disjoint *declarants*.

    This fits a SEPARATE IF exclusively for a cold-start generalisation test.
    Its metrics should not be represented as those of the deployed V3 model.
    All training/calibration/testing group IDs are disjoint. Feature baselines
    still follow the operational causal shared-commodity construction.
    """
    groups=np.asarray(sorted(df["declarant_id"].unique()))
    if len(groups)<50:
        raise ValueError("At least 50 declarants needed for group-disjoint cold test")
    rng=np.random.default_rng(seed)
    shuffled=rng.permutation(groups)
    nt=int(.7*len(groups))
    nc=int(.15*len(groups))
    train_g=set(shuffled[:nt])
    cal_g=set(shuffled[nt:nt+nc])
    test_g=set(shuffled[nt+nc:])
    if train_g & cal_g or train_g & test_g or cal_g & test_g:
        raise AssertionError("Unintended group leakage")
    features, windows=causal_features(df)
    ids=df["declarant_id"].to_numpy()
    normal=df["is_fraud_confirmed"].eq(False).to_numpy()
    labelled=df["is_fraud_confirmed"].notna().to_numpy()
    warm=windows[:,0]>=0
    train=np.flatnonzero(np.isin(ids,list(train_g)) & normal & warm)
    cal=np.flatnonzero(np.isin(ids,list(cal_g)) & normal & ~warm)
    test=np.flatnonzero(np.isin(ids,list(test_g)) & labelled & ~warm)
    if len(train)<200 or len(cal)<30 or len(test)<30:
        raise ValueError("Insufficient independent group test examples")
    scaler=StandardScaler().fit(features[train])
    x=scaler.transform(features)
    detector=IsolationForest(n_estimators=200,n_jobs=2,random_state=seed).fit(x[train])
    raw=-detector.score_samples(x)
    _, quantiles=_normalizer(raw[train],raw[train])
    score=_norm_apply(raw,quantiles)
    tau1=float(np.quantile(score[cal],.90,method="higher"))
    tau2=float(np.quantile(score[cal],.95,method="higher"))
    truth=df["is_fraud_confirmed"].iloc[test].astype(bool).to_numpy()
    return dict(
        scope="separate entity-disjoint IF cold-start test, not deployed V3",
        train_declarants=len(train_g),cal_declarants=len(cal_g),
        test_declarants=len(test_g),test_transactions=len(test),
        calibration_normals=len(cal),training_normals=len(train),
        level1=confusion(truth,score[test]>tau1),
        level2=confusion(truth,score[test]>tau2),
        caveat=("Cross-entity commodity baselines use causally prior records, "
                "including other groups. This is an entity-disjoint exploratory "
                "test, not prospective external validation.")
    )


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
    cold_check=group_disjoint_cold_validation(df)
    return dict(
        cold_start_group_test=cold_check,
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
