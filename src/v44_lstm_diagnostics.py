"""V4.4 read-only diagnostic: isolate raw LSTM errors, scaling, normalization.

No model fitting or re-calibration on held-out labels. Reconstruct the exact
fitted LSTM solely from V4 in-memory state to attribute extreme error sources.
Previously studied synthetic declarations are NOT independent validation.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.v4_integrated_shadow import train_integrated
from src.v31_coldstart import load_source_records
from src.v32_coldstart import isolated_history_features
from src.live_scoring_v3 import causal_features, _torch, _lstm_class, _lstm_errors, _norm_apply, FEATURES
from src.v42_policy_calibration import _calibrate, BUDGETS
from src.conditional_calibration import confusion

VERSION="mmadf-v44-lstm-stability-diagnostic-2026"
SEEDS=(11,23,42,57,101)
METHODS=("row_percentile","group_bootstrap")
BOOTSTRAPS=150
FEATURE_MODE="neutralized"


def distribution_summary(values):
    """Nonnegative raw MSE and signed normalized scores both supported."""
    a=np.asarray(values,dtype=float)
    if len(a)==0 or not np.isfinite(a).all():
        raise ValueError("Empty/nonfinite diagnostic cohort")
    return dict(n=len(a),p50=float(np.quantile(a,.50)),
        p95=float(np.quantile(a,.95)),
        p99=float(np.quantile(a,.99)),maximum=float(np.max(a)))


def normalization_audit(raw,reference):
    ref=np.asarray(raw[reference],dtype=float)
    q50,q95=np.quantile(ref,[.50,.95])
    width=max(float(q95-q50),1.e-9)
    return dict(training_error_p50=float(q50),training_error_p95=float(q95),
                denominator=float(width),floor_applied=bool(q95-q50<1.e-9))


def _feature_contributions(net,x,windows,indices,feature_names,top_n=20):
    """Only aggregated residual contribution from highest-error heldout windows.

    No declarant IDs, row IDs, raw declaration values, or label-level samples.
    """
    torch,_=_torch()
    samples=torch.as_tensor(x[windows[indices]],dtype=torch.float32)
    net.eval()
    with torch.no_grad():
        predictions=net(samples)
        losses=((predictions-samples)**2).mean(dim=1).cpu().numpy()
    if not np.isfinite(losses).all():
        raise ValueError("Nonfinite feature contributions")
    severity=losses.mean(axis=1)
    select=np.argsort(severity)[-min(int(top_n),len(indices)):]
    high=losses[select].mean(axis=0)
    baseline=losses.mean(axis=0)
    overall=float(np.sum(high))
    return pd.DataFrame(dict(feature=feature_names,
        top_error_feature_mse=high,all_test_feature_mse=baseline,
        fraction_of_top_total=np.divide(high,overall) if overall>0 else np.zeros_like(high)))


def _resolve_lstm_training_indices(frame,windows,meta):
    """Recover exact training windows and verify supplied indices if present."""
    group=frame.declarant_id.to_numpy()
    normal=frame.is_fraud_confirmed.eq(False).to_numpy()
    in_train=np.isin(group,meta["train_groups"])
    warm=windows[:,0]>=0
    candidates=np.flatnonzero(in_train & normal & warm)
    recovered=np.asarray([i for i in candidates
        if np.all(in_train[windows[i]]) and np.all(normal[windows[i]])],
        dtype=int)
    if len(recovered)<30:
        raise ValueError("Insufficient all-normal LSTM training windows")
    supplied=meta.get("lstm_training_indices")
    if supplied is not None and not np.array_equal(
            np.asarray(supplied,dtype=int),recovered):
        raise AssertionError("LSTM training indices disagree with V4 reconstruction")
    return recovered


def diagnose_seed(df,seed=42,epochs=8,bootstraps=BOOTSTRAPS):
    """Read-only: exact V4 fitted weights and same aligned feature transformation."""
    if int(seed) not in SEEDS:
        raise ValueError("Only preregistered V4.4 seeds supported")
    if int(bootstraps)<20:
        raise ValueError("At least 20 bootstrap draws required")
    frame=df.sort_values(["submission_time","dec_id"]).reset_index(drop=True)
    scored,meta,test=train_integrated(frame,seed=int(seed),epochs=epochs,
                                      risk_features_mode=FEATURE_MODE)
    groups=frame.declarant_id.to_numpy()
    features=isolated_history_features(frame,meta["train_groups"])
    features[:,1:3]=3.
    _,windows=causal_features(frame)
    x=meta["warm_detector"]["scaler"].transform(features)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite standardized values")
    warm=windows[:,0]>=0
    train=_resolve_lstm_training_indices(frame,windows,meta)
    cal=np.asarray(meta["warm_calibration_indices"],dtype=int)
    heldout=test[warm[test]]
    if min(map(len,(train,cal,heldout)))<30:
        raise ValueError("Insufficient windows for diagnostic cohorts")
    if not np.all(warm[np.r_[train,cal,heldout]]):
        raise AssertionError("Cold index in LSTM cohort")
    if len(set(groups[train])&set(groups[cal])) or len(set(groups[train])&set(groups[heldout])) or len(set(groups[cal])&set(groups[heldout])):
        raise AssertionError("Train/cal/test declarants overlap")
    net=_lstm_class()()
    net.load_state_dict(meta["lstm_state"])
    raw=_lstm_errors(net,windows,x)
    refs=np.r_[train,cal,heldout]
    if not np.isfinite(raw[refs]).all():
        raise ValueError("Nonfinite raw reconstruction errors")
    denom=normalization_audit(raw,train)
    expected=_norm_apply(raw[refs],meta["temporal_quantiles"])
    np.testing.assert_allclose(expected,meta["warm_lstm_all"][refs],
                               rtol=1.e-4,atol=1.e-4)
    raw_train=raw[train]
    cal_norm=frame.is_fraud_confirmed.iloc[cal].eq(False).to_numpy()
    if not np.all(cal_norm):
        raise AssertionError("Calibration must be normal-only")
    truth=frame.is_fraud_confirmed.iloc[heldout].astype(bool).to_numpy()
    parts={"train_normal":train,"cal_normal":cal,
           "test_normal":heldout[~truth],
           "test_fraud":heldout[truth],
           "test_all":heldout}
    summary=[]
    train_q99=float(np.quantile(raw_train,.99))
    for name,idx in parts.items():
        if not len(idx):
            continue
        rawstats=distribution_summary(raw[idx])
        normstats=distribution_summary(meta["warm_lstm_all"][idx])
        selected=x[windows[idx]]
        row=dict(version=VERSION,seed=int(seed),cohort=name,
            declarants=int(len(np.unique(groups[idx]))),
            normalizer_train_p50=denom["training_error_p50"],
            normalizer_train_p95=denom["training_error_p95"],
            normalizer_denominator=denom["denominator"],
            normalizer_floor_applied=denom["floor_applied"],
            raw_error_above_training_q99_fraction=float(np.mean(raw[idx]>train_q99)),
            standardized_abs_input_p95=float(np.quantile(np.abs(selected),.95)),
            standardized_abs_input_p99=float(np.quantile(np.abs(selected),.99)))
        row.update({"raw_"+k:v for k,v in rawstats.items()})
        row.update({"normalized_"+k:v for k,v in normstats.items()})
        summary.append(row)
    feature_names=list(FEATURES)
    if len(feature_names)!=x.shape[1]:
        raise AssertionError("Feature name/count mismatch")
    high=_feature_contributions(net,x,windows,heldout,feature_names)
    high.insert(0,"seed",int(seed))
    cold=scored.regime.to_numpy()=="IF-only"
    cold_cal=np.flatnonzero(np.isin(groups,meta["calibration_groups"]) &
                            frame.is_fraud_confirmed.eq(False).to_numpy() & cold)
    cold_test=test[cold[test]]
    cold_score=scored.if_score.to_numpy(dtype=float)
    if min(len(cold_cal),len(cold_test))<30:
        raise ValueError("Insufficient cold rows")
    cold_truth=frame.is_fraud_confirmed.iloc[cold_test].astype(bool).to_numpy()
    cold_out=[]
    for method in METHODS:
        for tier,budget in BUDGETS.items():
            threshold,upper=_calibrate(cold_score,cold_cal,groups,budget,method,
                int(seed)+1440+int(tier=="L2"),int(bootstraps))
            observed=confusion(cold_truth,cold_score[cold_test]>threshold)
            cold_out.append(dict(seed=int(seed),method=method,tier=tier,
                threshold=threshold,calibration_n=len(cold_cal),
                calibration_fpr=float(np.mean(cold_score[cold_cal]>threshold)),
                bootstrap_upper_calibration_fpr=upper,
                target_fpr=budget,**observed))
    return pd.DataFrame(summary),high,pd.DataFrame(cold_out)


def run_v44_seed(seed=42):
    df=load_source_records()
    summary,features,cold=diagnose_seed(df,seed=seed)
    return dict(version=VERSION,seed=int(seed),summary=summary,
        features=features,cold=cold,n=len(df),note=(
            "Research-only raw MSE / normalized score attribution from exact "
            "V4 neural weights, with neutralized historical risk fields. "
            "Extreme standardized inputs and small normalization spreads "
            "are descriptive candidate causes, not demonstrated causality. "
            "Prior synthetic records and overlapping seeds are not external "
            "validation. No model, score, threshold or production DB writes."))
