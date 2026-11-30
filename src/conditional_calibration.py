"""Regime-aware calibration for MMADF V3.

Cold start (no complete declarant sequence) and warm start (genuine LSTM
reconstruction available) have distinct reference distributions and thresholds.
Pure functions: training and inference use identical decision logic.
"""
from __future__ import annotations

import numpy as np

MIN_REFERENCE = 30


def _quantile(values, q):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("Cannot calibrate on empty or non-finite reference scores")
    # With strict >, this yields empirical calibration false-positive rate
    # no greater than the target apart from distribution shift.
    return float(np.quantile(values, q, method="higher"))


def _calibrated_levels(values, tau1, tau2):
    scores = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(scores)):
        raise ValueError("The selected detector produced a non-finite score")
    if tau2 < tau1:
        raise ValueError("Level 2 threshold must be >= Level 1 threshold")
    return np.where(scores > tau2, 2, np.where(scores > tau1, 1, 0))


def calibrate_regimes(if_scores, temporal_scores, normal_mask, weight,
                      min_reference=MIN_REFERENCE):
    """Fit thresholds without using held-out data or fraud labels.

    normal_mask must select ONLY legitimately labelled calibration rows in the
    chronological calibration period. Both regimes use their own distribution.
    """
    iff=np.asarray(if_scores,dtype=float)
    temporal=np.asarray(temporal_scores,dtype=float)
    mask=np.asarray(normal_mask,dtype=bool)
    if iff.shape!=temporal.shape or iff.shape!=mask.shape or iff.ndim!=1:
        raise ValueError("Score arrays and mask must have same 1-D shape")
    if np.any(~np.isfinite(iff)):
        raise ValueError("IF scores contain non-finite values")
    if not (0.0 <= weight <= 1.0):
        raise ValueError("Ensemble weight must be in [0,1]")
    valid= np.isfinite(temporal)
    cold=mask & ~valid
    warm=mask & valid
    if int(cold.sum()) < min_reference or int(warm.sum()) < min_reference:
        raise ValueError(
            f"Insufficient calibration normals: cold={int(cold.sum())}, "
            f"warm={int(warm.sum())}, minimum={min_reference}. "
            "Do not apply one regime's thresholds to the other."
        )
    hybrid = weight*iff+(1.0-weight)*np.where(valid,temporal,0.0)
    return dict(
        if_tau1=_quantile(iff[cold],.90),
        if_tau2=_quantile(iff[cold],.95),
        hybrid_tau1=_quantile(hybrid[warm],.90),
        hybrid_tau2=_quantile(hybrid[warm],.95),
        n_cold_calibration=int(cold.sum()),
        n_warm_calibration=int(warm.sum()),
        if_weight=float(weight),
        alert_budget_1=.10,alert_budget_2=.05,
        threshold_operator=">"
    )


def classify_regimes(if_scores, temporal_scores, calibration):
    """Return regime, continuous score, two-level alert decision."""
    iff=np.asarray(if_scores,dtype=float)
    temporal=np.asarray(temporal_scores,dtype=float)
    if iff.shape!=temporal.shape:
        raise ValueError("IF and LSTM dimensions disagree")
    w=float(calibration["if_weight"])
    warm=np.isfinite(temporal)
    score=np.where(warm,w*iff+(1.0-w)*np.where(warm,temporal,0.0),iff)
    thresholds_1=np.where(warm,calibration["hybrid_tau1"],calibration["if_tau1"])
    thresholds_2=np.where(warm,calibration["hybrid_tau2"],calibration["if_tau2"])
    if np.any(thresholds_2 < thresholds_1):
        raise ValueError("Alert tier thresholds are incorrectly ordered")
    decision=np.where(score>thresholds_2,2,np.where(score>thresholds_1,1,0))
    return dict(
        regime=np.where(warm,"IF+LSTM","IF-only"),
        score=score,alert_level=decision,
        tau1=thresholds_1,tau2=thresholds_2
    )


def confusion(y_true,level):
    truth=np.asarray(y_true,dtype=bool)
    pred=np.asarray(level,dtype=bool)
    if truth.shape!=pred.shape:
        raise ValueError("Labels and predictions differ in size")
    tp=int(np.count_nonzero(pred & truth))
    fp=int(np.count_nonzero(pred & ~truth))
    tn=int(np.count_nonzero(~pred & ~truth))
    fn=int(np.count_nonzero(~pred & truth))
    return dict(
        n=len(truth),tp=tp,fp=fp,tn=tn,fn=fn,
        precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),
        f1=2*tp/max(2*tp+fp+fn,1),fpr=fp/max(fp+tn,1)
    )
