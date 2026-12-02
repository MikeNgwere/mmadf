"""MMADF V4.2: frozen warm-policy selection and declarant-aware calibration audit.

Read-only, neutralized-risk-feature research. All scores come from one fitted
V4 training run. Thresholds use only NORMAL calibration declarants. Candidate
policy configurations are *predeclared*, not selected on test labels; a
retrospective descriptive ranking MUST NOT be used for model promotion.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.conditional_calibration import confusion
from src.v4_integrated_shadow import train_integrated
from src.v33_robust_calibration import group_robust_threshold
from src.v31_coldstart import load_source_records

VERSION="mmadf-v42-policy-calibration-shadow-2026"
SEED=42
BUDGETS={"L1":.10,"L2":.05}
CALIBRATION_METHODS=("row_percentile","group_bootstrap")
WARM_POLICIES=("LSTM-only","IF+LSTM","Hybrid-L1 / LSTM-L2")
FEATURE_MODE="neutralized"
BOOTSTRAPS=200


def _calibrate(scores,indices,groups,budget,method,seed,bootstraps):
    ref=np.asarray(scores[indices],dtype=float)
    if len(ref)<30 or not np.isfinite(ref).all():
        raise ValueError("Invalid normal reference scores")
    if method=="row_percentile":
        threshold=float(np.quantile(ref,1.-budget,method="higher"))
        upper=np.nan
    elif method=="group_bootstrap":
        robust=group_robust_threshold(ref,groups[indices],budget,int(seed),
                                      repetitions=bootstraps)
        threshold=float(robust["threshold"])
        upper=float(robust["bootstrap_upper_fpr"])
    else:
        raise ValueError("Unknown calibration policy")
    return threshold,upper


def _safe_tail(values):
    x=np.asarray(values,dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Nonfinite or missing score distribution")
    return tuple(map(float,np.quantile(x,[.50,.95,.99])))


def policy_alerts(warm_lstm,warm_hybrid,thresholds,policy):
    """Return nested [L1,L2] flags on identical warm declarations.

    With different Level1/Level2 models, L2 must explicitly require L1.
    Silently taking the union would corrupt high-priority nesting.
    """
    a=np.asarray(warm_lstm,dtype=float)
    b=np.asarray(warm_hybrid,dtype=float)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Warm scores must be finite and aligned")
    if policy=="LSTM-only":
        l1=a>thresholds["LSTM-only","L1"]
        l2=a>thresholds["LSTM-only","L2"]
    elif policy=="IF+LSTM":
        l1=b>thresholds["IF+LSTM","L1"]
        l2=b>thresholds["IF+LSTM","L2"]
    elif policy=="Hybrid-L1 / LSTM-L2":
        l1=b>thresholds["IF+LSTM","L1"]
        l2=(a>thresholds["LSTM-only","L2"]) & l1
    else:
        raise ValueError("Unrecognised warm policy")
    if np.any(l2 & ~l1):
        raise AssertionError("Level 2 alerts must be nested within Level 1")
    return l1,l2


def _report(y,pred,ids,region,seed,method,policy,tier):
    metrics=confusion(y,pred)
    return dict(version=VERSION,seed=int(seed),feature_mode=FEATURE_MODE,
        calibration_method=method,warm_policy=policy,regime=region,tier=tier,
        alert_count=int(np.sum(pred)),
        alerts_per_100=100*float(np.mean(pred)) if len(pred) else 0.,
        test_declarants=int(len(np.unique(ids))),
        target_fpr=BUDGETS[tier],
        exceeds_target=bool(metrics["fpr"]>BUDGETS[tier]),
        **metrics)


def evaluate_v42(df,seed=SEED,epochs=8,bootstraps=BOOTSTRAPS):
    """Paired held-out declarant evaluation, no test-based threshold tuning."""
    if bootstraps<20:
        raise ValueError("At least 20 cluster bootstrap resamples required")
    frame=df.sort_values(["submission_time","dec_id"]).reset_index(drop=True)
    scored,meta,test=train_integrated(frame,seed=int(seed),epochs=epochs,
                                      risk_features_mode=FEATURE_MODE)
    ids=frame.declarant_id.to_numpy()
    y=frame.is_fraud_confirmed.iloc[test].astype(bool).to_numpy()
    warm=scored.regime.to_numpy()=="IF+LSTM"
    test_warm=test[warm[test]]
    test_cold=test[~warm[test]]
    if min(len(test_warm),len(test_cold))<30:
        raise ValueError("Insufficient group-disjoint test regimes")

    sources={
        "LSTM-only":np.asarray(meta["warm_lstm_all"],dtype=float),
        "IF+LSTM":np.asarray(scored.score.to_numpy(),dtype=float)}
    cal=np.asarray(meta["warm_calibration_indices"],dtype=int)
    cal_group=ids[cal]
    if len(np.unique(cal_group))<15:
        raise ValueError("Insufficient normal calibration declarants")
    for name,values in sources.items():
        if not np.isfinite(values[np.r_[cal,test_warm]]).all():
            raise ValueError("Nonfinite "+name+" scores")

    records=[]
    diagnostics=[]
    for method in CALIBRATION_METHODS:
        thresholds={}
        reference_upper={}
        for name,raw in sources.items():
            for tier,budget in BUDGETS.items():
                threshold,upper=_calibrate(
                    raw,cal,ids,budget,method,
                    seed+410+int(name=="LSTM-only")*10+int(tier=="L2"),
                    bootstraps)
                thresholds[name,tier]=threshold
                reference_upper[name,tier]=upper
        for name,raw in sources.items():
            c50,c95,c99=_safe_tail(raw[cal])
            t50,t95,t99=_safe_tail(raw[test_warm])
            for tier,budget in BUDGETS.items():
                threshold=thresholds[name,tier]
                diagnostics.append(dict(
                    seed=int(seed),feature_mode=FEATURE_MODE,
                    calibration_method=method,arm=name,tier=tier,
                    threshold=threshold,calibration_n=len(cal),
                    calibration_declarants=len(np.unique(cal_group)),
                    calibration_fpr=float(np.mean(raw[cal]>threshold)),
                    bootstrap_upper_calibration_fpr=reference_upper[name,tier],
                    test_normal_fpr=float(np.mean(
                        raw[test_warm][~frame.is_fraud_confirmed.iloc[test_warm].astype(bool).to_numpy()]>threshold)),
                    cal_p50=c50,cal_p95=c95,cal_p99=c99,
                    test_p50=t50,test_p95=t95,test_p99=t99,
                    tail_p95_difference=t95-c95,
                    tail_p99_difference=t99-c99))
        for policy in WARM_POLICIES:
            pred_l1,pred_l2=policy_alerts(
                sources["LSTM-only"][test_warm],
                sources["IF+LSTM"][test_warm],thresholds,policy)
            for tier,warm_flags in (("L1",pred_l1),("L2",pred_l2)):
                # Cold arm is frozen across warm policies and calibration
                # methods; only the warm policy is varied.
                cold_level=1 if tier=="L1" else 2
                cold_flags=(scored.alert_level.to_numpy()[test_cold]
                            >=cold_level)
                for region,rows,flags in (
                    ("Warm",test_warm,warm_flags),
                    ("Cold",test_cold,cold_flags)):
                    records.append(_report(
                        frame.is_fraud_confirmed.iloc[rows].astype(bool).to_numpy(),
                        flags,ids[rows],region,seed,method,policy,tier))
                full_flags=np.zeros(len(test),dtype=bool)
                full_flags[warm[test]]=warm_flags
                full_flags[~warm[test]]=cold_flags
                records.append(_report(
                    y,full_flags,ids[test],"All",seed,method,policy,tier))
    metrics=pd.DataFrame(records)
    calibration=pd.DataFrame(diagnostics)
    return metrics,calibration


def run_v42_study():
    df=load_source_records()
    metrics,calibration=evaluate_v42(df)
    return dict(version=VERSION,metrics=metrics,calibration=calibration,
        n=int(len(df)),note=(
            "Exploratory policy comparison on previously studied synthetic "
            "declarations. Warm policies share identical fitted detectors "
            "and held-out declarations. Calibration uses normal-labelled "
            "separate declarants only; threshold selection never uses test "
            "fraud outcomes. High-priority mixed-model alerts require Level1. "
            "Bootstrap upper calibration FPR is not an independent test "
            "guarantee. No production score, alert or model writes. "
            "No independent prospective validation performed."))
