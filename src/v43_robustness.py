"""MMADF V4.3: exploratory cold calibration and warm score-tail robustness.

Single declarant-disjoint seed per invocation to bound Streamlit resources.
No model/threshold fitting from held-out labels. No database writes.
Repeated seeds overlap in source data: do not treat as independent validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.conditional_calibration import confusion
from src.v4_integrated_shadow import train_integrated
from src.v33_robust_calibration import group_robust_threshold
from src.v32_coldstart import paired_interval
from src.v31_coldstart import load_source_records
from src.v42_policy_calibration import _calibrate, BUDGETS

VERSION="mmadf-v43-robustness-shadow-2026"
SEEDS=(11,23,42,57,101)
METHODS=("row_percentile","group_bootstrap")
BOOTSTRAPS=150


def _quantiles(x):
    x=np.asarray(x,dtype=float)
    if len(x)<10 or not np.isfinite(x).all():
        raise ValueError("At least 10 finite score observations required")
    return (float(np.quantile(x,.50)),float(np.quantile(x,.95)),
            float(np.quantile(x,.99)))


def _report(y,pred,ids,seed,method,tier,regime):
    m=confusion(y,pred)
    return dict(version=VERSION,seed=int(seed),feature_mode="neutralized",
        calibration_method=method,tier=tier,regime=regime,
        test_declarants=int(len(np.unique(ids))),
        alert_count=int(np.count_nonzero(pred)),
        target_fpr=BUDGETS[tier],
        exceeds_target=bool(m["fpr"]>BUDGETS[tier]),**m)


def evaluate_v43_seed(df,seed=42,epochs=8,bootstraps=BOOTSTRAPS):
    """Use frozen V4 cold IF + warm LSTM, compare calibration methods per regime."""
    if int(seed) not in SEEDS:
        raise ValueError("Use one of five predeclared V4.3 seeds")
    if bootstraps<20:
        raise ValueError("Need at least 20 cluster bootstrap resamples")
    df=df.sort_values(["submission_time","dec_id"]).reset_index(drop=True)
    scored,meta,test=train_integrated(df,seed=int(seed),epochs=epochs,
                                      risk_features_mode="neutralized")
    ids=df.declarant_id.to_numpy()
    labelled=df.is_fraud_confirmed.notna().to_numpy()
    normal=df.is_fraud_confirmed.eq(False).to_numpy()
    cold=scored.regime.to_numpy()=="IF-only"
    cal_groups=np.isin(ids,meta["calibration_groups"])
    cold_cal=np.flatnonzero(cal_groups & normal & cold)
    warm_cal=np.asarray(meta["warm_calibration_indices"],dtype=int)
    cold_test=test[cold[test]]
    warm_test=test[~cold[test]]
    if min(map(len,(cold_cal,warm_cal,cold_test,warm_test)))<30:
        raise ValueError("Insufficient cold/warm calibration/evaluation records")
    if np.any(~labelled[test]):
        raise AssertionError("Unlabelled held-out evaluation rows")

    cold_score=scored.if_score.to_numpy(dtype=float)
    warm_score=np.asarray(meta["warm_lstm_all"],dtype=float)
    rows=[]; tails=[]; paired=[]
    decisions={}
    for regime,raw,cal,evaluation in (
        ("Cold IF",cold_score,cold_cal,cold_test),
        ("Warm LSTM",warm_score,warm_cal,warm_test)):
        yy=df.is_fraud_confirmed.iloc[evaluation].astype(bool).to_numpy()
        for cohort,idx in (
            ("normal_calibration",cal),
            ("test_normal",evaluation[~yy]),
            ("test_fraud",evaluation[yy]),
            ("test_all",evaluation)):
            if len(idx)>=10:
                q50,q95,q99=_quantiles(raw[idx])
                tails.append(dict(seed=int(seed),regime=regime,cohort=cohort,
                    n=int(len(idx)),declarants=int(len(np.unique(ids[idx]))),
                    p50=q50,p95=q95,p99=q99,
                    note=("Retrospective scores only; test labels are used "
                          "to describe distributions, never fit thresholds")))
        for method in METHODS:
            t={}
            for tier,budget in BUDGETS.items():
                cutoff,upper=_calibrate(raw,cal,ids,budget,method,
                    int(seed)+1300+(0 if regime=="Cold IF" else 200)
                    +int(tier=="L2"),bootstraps)
                t[tier]=cutoff
                predict=(raw[evaluation]>cutoff)
                decisions[regime,method,tier]=predict
                record=_report(yy,predict,ids[evaluation],seed,method,tier,regime)
                record.update(threshold=cutoff,calibration_n=len(cal),
                    calibration_declarants=int(len(np.unique(ids[cal]))),
                    calibration_fpr=float(np.mean(raw[cal]>cutoff)),
                    bootstrap_upper_calibration_fpr=upper)
                rows.append(record)
            if t["L2"]<t["L1"]:
                raise AssertionError("Level 2 threshold cannot be below Level 1")
    for regime,evaluation in (("Cold IF",cold_test),("Warm LSTM",warm_test)):
        yy=df.is_fraud_confirmed.iloc[evaluation].astype(bool).to_numpy()
        for tier in BUDGETS:
            robust=decisions[regime,"group_bootstrap",tier]
            baseline=decisions[regime,"row_percentile",tier]
            # Clustered paired uncertainty for bootstrap minus percentile.
            ci=paired_interval(yy,ids[evaluation],robust,baseline,
                int(seed)*100+int(regime=="Warm LSTM")*10+int(tier=="L2"),
                n_boot=bootstraps)
            a=confusion(yy,robust);b=confusion(yy,baseline)
            paired.append(dict(seed=int(seed),regime=regime,tier=tier,
                comparison="bootstrap minus row_percentile",
                delta_f1=a["f1"]-b["f1"],delta_recall=a["recall"]-b["recall"],
                delta_fpr=a["fpr"]-b["fpr"],**ci))
    return pd.DataFrame(rows),pd.DataFrame(tails),pd.DataFrame(paired)


def summarize_v43(metrics):
    """Descriptive across overlapping splits, not confirmatory significance."""
    if metrics.empty:
        return pd.DataFrame()
    return (metrics.groupby(["regime","calibration_method","tier"],as_index=False)
        .agg(splits=("seed","nunique"),
             mean_f1=("f1","mean"),min_f1=("f1","min"),max_f1=("f1","max"),
             mean_recall=("recall","mean"),
             mean_fpr=("fpr","mean"),
             min_fpr=("fpr","min"),max_fpr=("fpr","max"),
             splits_above_target=("exceeds_target","sum")))


def run_v43_seed(seed=42):
    df=load_source_records()
    metrics,tails,paired=evaluate_v43_seed(df,seed=seed)
    return dict(version=VERSION,seed=int(seed),metrics=metrics,tails=tails,
        paired=paired,n=len(df),note=(
            "Single-seed exploratory, overlapping group-disjoint synthetic "
            "data study. Run different predeclared seeds separately. Bootstrap "
            "uncertainty is clustered within evaluation declarants; repeated "
            "splits are NOT independent replications. Current risk fields "
            "are neutralized; no independently sourced data, model promotion "
            "or operational database writes."))
