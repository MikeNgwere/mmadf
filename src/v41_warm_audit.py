"""MMADF V4.1: controlled warm IF/LSTM ablation and point-in-time risk audit.

Research-only; no DB writes, model promotion, or external-validation claim.
Warm components are evaluated on exactly the same test transactions, with
component-specific thresholds fitted ONLY on normal calibration declarants.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.conditional_calibration import confusion
from src.live_scoring_v3 import causal_features
from src.v4_integrated_shadow import train_integrated, _thresholds, IF_WEIGHT
from src.v31_coldstart import load_source_records

VERSION = "mmadf-v41-warm-ablation-audit-2026"
FPR_TARGET = {"L1":.10,"L2":.05}
MODES = ("as_stored","neutralized")
ARMS = ("IF-only warm","LSTM-only warm","IF+LSTM warm")


def audit_risk_availability(df):
    """Describe measurable risk-history limitations; never infer history.

    Source joins provide current declarant risk tier and commodity category,
    not point-in-time snapshots. Removing them is a *sensitivity analysis*,
    not proof that any specific historical value was incorrect.
    """
    items=[]
    for field,source,snapshot in (
        ("declarant_risk_tier","declarants.risk_tier",False),
        ("hs_risk_category","commodities.risk_category",False),
    ):
        values=pd.to_numeric(df[field],errors="coerce")
        items.append(dict(field=field,source=source,
            null_count=int(values.isna().sum()),
            distinct_values=int(values.nunique(dropna=True)),
            submission_time_snapshot_available=snapshot,
            risk="Unverified historical availability",
            action="Obtain effective-dated snapshots before prospective claims"))
    return pd.DataFrame(items)


def _regime_audit(scores,truth,groups,cal_reference,cutoff,tier,arm,mode):
    normal=~truth
    if int(normal.sum())==0:
        raise ValueError("No labelled normal test records")
    pred=scores>cutoff
    stats=confusion(truth,pred)
    # Distribution of alarm frequency across declarants with normal test rows.
    frame=pd.DataFrame(dict(declarant_id=groups,normal=normal,flag=pred))
    reference=(frame[frame.normal].groupby("declarant_id")["flag"]
               .mean().to_numpy(dtype=float))
    if len(reference)==0:
        raise ValueError("No normal test declarants")
    return dict(
        feature_mode=mode,arm=arm,tier=tier,
        threshold=cutoff,calibration_normal_n=len(cal_reference),
        calibration_fpr=float(np.mean(cal_reference>cutoff)),
        test_group_normal_fpr_p50=float(np.quantile(reference,.50)),
        test_group_normal_fpr_p90=float(np.quantile(reference,.90)),
        target_fpr=FPR_TARGET[tier],
        exceeds_target=bool(stats["fpr"]>FPR_TARGET[tier]),
        **stats)


def evaluate_warm_ablation(df,seed=42,epochs=8,modes=MODES):
    """Fit normal/as-stored and risk-neutralized models on identical group IDs.

    No held-out labels used in model/threshold selection. Always report
    whether exclusion of mutable risk attributes changes warm outcomes.
    """
    frame=df.sort_values(["submission_time","dec_id"]).reset_index(drop=True)
    warm_results=[]
    calibration_details=[]
    try:
        risk_audit=audit_risk_availability(frame)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"V4.1 stage=risk_feature_audit; error={type(exc).__name__}; "
            f"detail={str(exc)[:200]}") from exc
    modes=tuple(modes)
    if not modes or len(set(modes))!=len(modes) or any(mode not in MODES for mode in modes):
        raise ValueError("Unknown or repeated V4.1 feature modes")
    observed_test=None
    for mode in modes:
        try:
            scored,meta,test=train_integrated(frame,seed=seed,epochs=epochs,
                                             risk_features_mode=mode)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"V4.1 stage=train_integrated mode={mode}; "
                f"error={type(exc).__name__}; detail={str(exc)[:200]}") from exc
        if observed_test is not None and not np.array_equal(test,observed_test):
            raise AssertionError("Ablation test records differ between modes")
        observed_test=test
        all_regimes=scored.regime.to_numpy()
        warm_test=test[all_regimes[test]=="IF+LSTM"]
        cold_test=test[all_regimes[test]=="IF-only"]
        if len(warm_test)<30 or len(cold_test)<30:
            raise ValueError("Both regimes must contain held-out declarations")
        cal=np.asarray(meta["warm_calibration_indices"],dtype=int)
        truth=frame.is_fraud_confirmed.iloc[warm_test].astype(bool).to_numpy()
        group_ids=frame.declarant_id.iloc[warm_test].to_numpy()
        arms={
            "IF-only warm":np.asarray(meta["warm_if_all"],dtype=float),
            "LSTM-only warm":np.asarray(meta["warm_lstm_all"],dtype=float),
            "IF+LSTM warm":scored.score.to_numpy(dtype=float),
        }
        for arm,raw in arms.items():
            try:
                ref_idx=np.concatenate((cal,warm_test)).astype(int)
                selected=np.asarray(raw[ref_idx],dtype=np.float64)
            except (TypeError, ValueError, IndexError) as exc:
                raise RuntimeError(
                    f"V4.1 stage=warm_array_selection mode={mode} arm={arm}; "
                    f"error={type(exc).__name__}; detail={str(exc)[:200]}") from exc
            if not np.isfinite(selected).all():
                raise ValueError("Non-finite warm component scores")
            try:
                t1,t2=_thresholds(raw,cal)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"V4.1 stage=thresholds mode={mode} arm={arm}; "
                    f"error={type(exc).__name__}; detail={str(exc)[:200]}") from exc
            for tier,threshold in (("L1",t1),("L2",t2)):
                try:
                    entry=_regime_audit(
                        raw[warm_test],truth,group_ids,raw[cal],
                        threshold,tier,arm,mode)
                except (TypeError, ValueError) as exc:
                    raise RuntimeError(
                        f"V4.1 stage=regime_audit mode={mode} arm={arm} tier={tier}; "
                        f"error={type(exc).__name__}; detail={str(exc)[:200]}") from exc
                entry["seed"]=int(seed)
                entry["n_test_warm"]=len(warm_test)
                warm_results.append(entry)
                calibration_details.append(dict(seed=int(seed),feature_mode=mode,
                    arm=arm,tier=tier,threshold=threshold,
                    n_cal=len(cal),
                    n_test=len(warm_test),
                    calibration_score_p50=float(np.quantile(raw[cal],.50)),
                    calibration_score_p95=float(np.quantile(raw[cal],.95)),
                    test_score_p50=float(np.quantile(raw[warm_test],.50)),
                    test_score_p95=float(np.quantile(raw[warm_test],.95))))
    return (pd.DataFrame(warm_results),pd.DataFrame(calibration_details),
            risk_audit)


def run_v41_study(modes=MODES):
    try:
        df=load_source_records()
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"V4.1 stage=load_source_records; error={type(exc).__name__}; "
            f"detail={str(exc)[:200]}") from exc
    metrics,calibration,feature_audit=evaluate_warm_ablation(df,modes=modes)
    return dict(version=VERSION,feature_modes=tuple(modes),metrics=metrics,calibration=calibration,
        feature_audit=feature_audit,n=len(df),
        note=("Exploratory single-seed declarant-disjoint retrospective "
              "ablation of previously inspected synthetic data; warm arms "
              "score exactly the same held-out records. Current risk fields "
              "lack historical effective-date evidence. As-stored and "
              "neutralized comparisons are not external validation. "
              "No operational writes or model promotion."))
