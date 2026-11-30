"""MMADF V3.3: declarant-cluster-aware cold-start threshold calibration.

Read-only research evaluation: the IF model/feature engineering are identical
to the V3.2 isolated cold-start arm. Only threshold calibration changes.
No production predictions, alert rows or model artifacts are written.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from src.v32_coldstart import isolated_history_features, split_groups, if_scores, paired_interval
from src.v31_coldstart import SEEDS, _cold_mask, load_source_records
from src.conditional_calibration import confusion

VERSION = "mmadf-v33-group-calibration-study"
ALERT_BUDGETS = {"L1": .10, "L2": .05}
SEED_OFFSET = 9000
BOOTSTRAPS = 400
UPPER_CONFIDENCE = .90
# Predeclared candidate quantiles, not tuned on held-out test outcomes.
QUANTILES = np.round(np.arange(.90, 1.001, .01), 2)


def _calibration_bootstrap_matrix(groups, seed, repeats):
    """Group-bootstrap frequency weights for CALIBRATION normal rows only."""
    groups = np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    if len(unique) < 15:
        raise ValueError("Need >=15 calibration declarants")
    rng = np.random.default_rng(int(seed))
    counts = np.empty((repeats, len(unique)), dtype=np.int16)
    for k in range(repeats):
        drawn = rng.integers(0, len(unique), size=len(unique))
        counts[k] = np.bincount(drawn, minlength=len(unique))
    return counts[:, inverse]


def group_robust_threshold(scores, groups, budget, seed, repetitions=BOOTSTRAPS):
    """Lowest reference quantile meeting a calibration-only cluster FPR bound.

    Higher thresholds reduce positives. The 90th percentile of bootstrap
    FPR across declarant resamples must be <= budget. A threshold at the
    maximum score is always a safe fallback for the calibration set, but
    not a guarantee on future groups.
    """
    s=np.asarray(scores, dtype=float)
    ids=np.asarray(groups)
    if s.ndim!=1 or len(s)!=len(ids) or len(s)<30:
        raise ValueError("Invalid calibration score/group arrays")
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite calibration scores")
    if not 0 < budget < 1:
        raise ValueError("Budget must lie in (0,1)")
    weights=_calibration_bootstrap_matrix(ids,seed,repetitions)
    denominators=weights.sum(axis=1)
    candidates=sorted(set(float(np.quantile(s,q,method="higher"))
                          for q in QUANTILES))
    for threshold in candidates:
        exceed=(s > threshold).astype(float)
        fpr=(weights@exceed)/np.maximum(denominators,1)
        upper=float(np.quantile(fpr,UPPER_CONFIDENCE))
        if upper <= budget+1.e-12:
            return dict(threshold=threshold,bootstrap_upper_fpr=upper,
                        calibration_fpr=float(exceed.mean()),
                        calibration_groups=len(np.unique(ids)),
                        method="group_bootstrap_90pct_upper")
    # The 100% candidate always exists, and strict > yields no calibration
    # alerts; this branch is defensive against numerical issues.
    return dict(threshold=float(np.max(s)),
                bootstrap_upper_fpr=0.,calibration_fpr=0.,
                calibration_groups=len(np.unique(ids)),
                method="max_score_fallback")


def _point_threshold(scores, q):
    return float(np.quantile(scores,q,method="higher"))


def evaluate_v33(df, seeds=SEEDS, bootstraps=BOOTSTRAPS):
    """Compare V3.2 percentile vs V3.3 cluster-bootstrap calibration.

    Train/cal/test DECLARANTS never overlap within a split. Both methods
    share exactly the same trained detector and test predictions' raw scores.
    The protected test fraud labels are consulted only for evaluation.
    """
    df=df.sort_values(["submission_time","dec_id"]).reset_index(drop=True)
    entity=df.declarant_id.to_numpy()
    legitimate=df.is_fraud_confirmed.eq(False).to_numpy()
    labelled=df.is_fraud_confirmed.notna().to_numpy()
    cold=_cold_mask(df)
    records,paired=[],[]
    for seed in seeds:
        train_g,cal_g,test_g=split_groups(df,int(seed))
        train=np.flatnonzero(np.isin(entity,train_g)&legitimate&cold)
        cal=np.flatnonzero(np.isin(entity,cal_g)&legitimate&cold)
        test=np.flatnonzero(np.isin(entity,test_g)&labelled&cold)
        if min(map(len,(train,cal,test))) < 30:
            raise ValueError("Not enough normal cold training/calibration/test examples")
        features=isolated_history_features(df,train_g)
        scores=if_scores(features,train,seed)
        y=df.is_fraud_confirmed.iloc[test].astype(bool).to_numpy()
        policies={}
        for tier,budget in ALERT_BUDGETS.items():
            base=_point_threshold(scores[cal],1-budget)
            robust=group_robust_threshold(
                scores[cal],entity[cal],budget,seed+SEED_OFFSET+int(tier=="L2"),
                repetitions=bootstraps)
            for policy,cutoff in (
                ("V3.2 row-percentile",base),
                ("V3.3 group-bootstrap",robust["threshold"])):
                pred=scores[test]>cutoff
                policies[policy,tier]=pred
                summary=confusion(y,pred)
                records.append(dict(seed=int(seed),tier=tier,model=policy,
                    n_training=len(train),n_calibration=len(cal),
                    n_test=len(test),test_declarants=len(test_g),
                    cutoff=float(cutoff),
                    calibration_fpr=float(np.mean(scores[cal]>cutoff)),
                    bootstrap_upper_calibration_fpr=(
                        robust["bootstrap_upper_fpr"]
                        if policy=="V3.3 group-bootstrap" else np.nan),
                    **summary))
            a=policies["V3.3 group-bootstrap",tier]
            b=policies["V3.2 row-percentile",tier]
            ma,mb=confusion(y,a),confusion(y,b)
            interval=paired_interval(
                y,entity[test],a,b,int(seed)*100+int(tier=="L2"))
            paired.append(dict(seed=int(seed),tier=tier,
                delta_f1=ma["f1"]-mb["f1"],
                delta_recall=ma["recall"]-mb["recall"],
                delta_fpr=ma["fpr"]-mb["fpr"],
                **interval))
    return pd.DataFrame(records),pd.DataFrame(paired)


def summarize(metrics):
    return metrics.groupby(["model","tier"],as_index=False).agg(
        n_splits=("seed","nunique"),
        avg_precision=("precision","mean"),
        avg_recall=("recall","mean"),
        avg_f1=("f1","mean"),
        avg_fpr=("fpr","mean"),
        min_fpr=("fpr","min"),
        max_fpr=("fpr","max"),
    )


def run_v33_study():
    df=load_source_records()
    metrics,paired=evaluate_v33(df)
    return dict(
        version=VERSION,metrics=metrics,paired=paired,
        summary=summarize(metrics),n=int(len(df)),
        note=("Exploratory, repeated and overlapping declarant-disjoint "
              "splits of previously inspected synthetic transactions. "
              "Cluster bootstrap controls calibration uncertainty, not "
              "prospective held-out FPR. No live model or scores changed.")
    )
