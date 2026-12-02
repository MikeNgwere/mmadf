"""MMADF V4: integrated two-regime IF/LSTM research candidate.

No DB writes, no deployed model promotion. Trains dedicated cold IF and warm
IF + genuine PyTorch LSTM, independently calibrates each regime using normal
rows from disjoint declarants and evaluates both on unseen declarant groups.
This is an exploratory held-out GROUP test on an already studied dataset, not
prospective or external validation.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

from src.conditional_calibration import confusion
from src.live_scoring_v3 import (
    SEQ_LEN, _torch, _lstm_class, _lstm_errors, _normalizer, _norm_apply,
    causal_features,
)
from src.v32_coldstart import split_groups, isolated_history_features
from src.v31_coldstart import load_source_records

VERSION = "mmadf-v4-integrated-shadow-2026"
IF_WEIGHT = .25  # Frozen from previously examined V3; NOT retuned on test set.
SEED = 42


def _fit_if(features, index, seed):
    scaler=StandardScaler().fit(features[index])
    scaled=scaler.transform(features)
    detector=IsolationForest(n_estimators=200,random_state=int(seed),
                             n_jobs=2,contamination="auto").fit(scaled[index])
    raw=-detector.score_samples(scaled)
    normalised, quantiles=_normalizer(raw,raw[index])
    return dict(scaler=scaler,model=detector,quantiles=quantiles),normalised,scaled


def _train_lstm(x, windows, indices, seed, epochs):
    torch,_=_torch()
    if epochs<1:
        raise ValueError("At least one LSTM training epoch required")
    torch.manual_seed(int(seed))
    net=_lstm_class()()
    data=torch.tensor(x[windows[indices]],dtype=torch.float32)
    optimiser=torch.optim.Adam(net.parameters(),lr=.001)
    net.train()
    for _ in range(epochs):
        for batch in data[torch.randperm(len(data))].split(128):
            optimiser.zero_grad()
            loss=((net(batch)-batch)**2).mean()
            loss.backward()
            optimiser.step()
    return net


def _thresholds(values, ref):
    normal=values[ref]
    if len(normal)<30 or not np.isfinite(normal).all():
        raise ValueError("Insufficient finite normal calibration examples")
    t1=float(np.quantile(normal,.90,method="higher"))
    t2=float(np.quantile(normal,.95,method="higher"))
    if t2<t1:
        raise AssertionError("Invalid alert-tier thresholds")
    return t1,t2


def train_integrated(df,seed=SEED,epochs=8,risk_features_mode="as_stored"):
    """Train/calibrate once; output shadow scores and immutable-like fit metadata.

    All fit/reference rows belong to distinct training/calibration declarants.
    No evaluation labels enter model-fitting, threshold selection, or weights.
    """
    df=df.sort_values(["submission_time","dec_id"]).reset_index(drop=True)
    if not df.dec_id.is_unique:
        raise ValueError("Duplicate declaration ID")
    groups=df.declarant_id.to_numpy()
    train_groups,cal_groups,test_groups=split_groups(df,int(seed))
    legitimate=df.is_fraud_confirmed.eq(False).to_numpy()
    labelled=df.is_fraud_confirmed.notna().to_numpy()
    features,windows=causal_features(df)
    # Replace shared commodity history to exclude held-out declarants from
    # the training reference pool. Other features stay causal per declarant.
    features=isolated_history_features(df,train_groups)
    if risk_features_mode == "neutralized":
        # Current mutable risk categories lack submission-time snapshots.
        # Replace with a neutral constant BEFORE scaler/model/LSTM fitting.
        features[:, 1:3] = 3.
    elif risk_features_mode != "as_stored":
        raise ValueError("Unknown risk feature mode")
    warm=(windows[:,0]>=0)
    training_group=np.isin(groups,train_groups)
    calibration_group=np.isin(groups,cal_groups)
    test_group=np.isin(groups,test_groups)
    cold_train=np.flatnonzero(training_group & legitimate & ~warm)
    warm_train=np.flatnonzero(training_group & legitimate & warm)
    cold_cal=np.flatnonzero(calibration_group & legitimate & ~warm)
    warm_cal=np.flatnonzero(calibration_group & legitimate & warm)
    evaluation=np.flatnonzero(test_group & labelled)
    if min(len(cold_train),len(warm_train),len(cold_cal),len(warm_cal),len(evaluation))<30:
        raise ValueError("Not enough group-disjoint examples for two-regime evaluation")
    cold_model,cold_scores,_=_fit_if(features,cold_train,seed)
    warm_model,if_scores,x=_fit_if(features,warm_train,seed)
    training_lstm=np.asarray([
        i for i in warm_train
        if np.all(training_group[windows[i]])
        and np.all(legitimate[windows[i]])
    ],dtype=int)
    if len(training_lstm)<30:
        raise ValueError("Not enough all-normal training windows for real LSTM")
    net=_train_lstm(x,windows,training_lstm,seed,epochs)
    errors=_lstm_errors(net,windows,x)
    temporal_q=_normalizer(errors[training_lstm],errors[training_lstm])[1]
    temporal=_norm_apply(errors,temporal_q)
    hybrid=IF_WEIGHT*if_scores+(1.-IF_WEIGHT)*np.where(np.isfinite(temporal),temporal,0.)
    cold_t1,cold_t2=_thresholds(cold_scores,cold_cal)
    warm_t1,warm_t2=_thresholds(hybrid,warm_cal)
    chosen=np.where(warm,hybrid,cold_scores)
    tau1=np.where(warm,warm_t1,cold_t1)
    tau2=np.where(warm,warm_t2,cold_t2)
    level=np.where(chosen>tau2,2,np.where(chosen>tau1,1,0))
    if not np.isfinite(chosen).all() or not np.all(tau2>=tau1):
        raise AssertionError("Invalid integrated model results")
    scoring=pd.DataFrame(dict(dec_id=df.dec_id.to_numpy(),declarant_id=groups,
        regime=np.where(warm,"IF+LSTM","IF-only"),
        score=chosen,if_score=np.where(warm,if_scores,cold_scores),
        lstm_score=temporal,alert_level=level,
        applied_tau1=tau1,applied_tau2=tau2))
    # Cal/test group definitions are returned solely for reporting/verification.
    metadata=dict(version=VERSION,seed=int(seed),seq_len=SEQ_LEN,
        risk_features_mode=risk_features_mode,
        if_weight=IF_WEIGHT,
        train_groups=tuple(map(int,train_groups)),
        calibration_groups=tuple(map(int,cal_groups)),
        evaluation_groups=tuple(map(int,test_groups)),
        cold_train_n=len(cold_train),warm_train_n=len(warm_train),
        lstm_windows_n=len(training_lstm),
        cold_cal_n=len(cold_cal),warm_cal_n=len(warm_cal),
        cold_tau1=cold_t1,cold_tau2=cold_t2,
        warm_tau1=warm_t1,warm_tau2=warm_t2,
        # In-memory only: candidate artifacts are not persisted.
        cold_detector=cold_model,warm_detector=warm_model,
        lstm_state={k:v.cpu().clone() for k,v in net.state_dict().items()},
        temporal_quantiles=temporal_q,
        warm_if_all=if_scores,warm_lstm_all=temporal,
        warm_calibration_indices=warm_cal,
        lstm_training_indices=training_lstm)
    return scoring,metadata,evaluation


def evaluate_integrated(df,seeds=(42,),epochs=8):
    """Report both regimes, combined confusion, and FPR per fold.

    A temporal split among existing records has no cold test rows. We use
    held-out DECLARANT identities instead; this is a different hypothesis,
    NOT an independent future collection or prospective deployment.
    """
    records=[]
    details=[]
    for seed in seeds:
        scores,meta,test_index=train_integrated(df,seed,epochs)
        sorted_df=df.sort_values(["submission_time","dec_id"]).reset_index(drop=True)
        labels=sorted_df.is_fraud_confirmed.iloc[test_index].astype(bool).to_numpy()
        test=scores.iloc[test_index].copy()
        for regime in ("All","IF-only","IF+LSTM"):
            keep=np.ones(len(test),dtype=bool) if regime=="All" else test.regime.eq(regime).to_numpy()
            for tier,level in (("L1",1),("L2",2)):
                metric=confusion(labels[keep],test.alert_level.to_numpy()[keep]>=level)
                records.append(dict(
                    seed=int(seed),version=VERSION,regime=regime,tier=tier,
                    train_declarants=len(meta["train_groups"]),
                    cal_declarants=len(meta["calibration_groups"]),
                    test_declarants=len(meta["evaluation_groups"]),
                    cold_cal_n=meta["cold_cal_n"],warm_cal_n=meta["warm_cal_n"],
                    **metric))
        # Never include labels in the inference table; labels are separate
        # here solely for retrospective metric calculation.
        details.append(dict(seed=int(seed),cold_tau1=meta["cold_tau1"],
            cold_tau2=meta["cold_tau2"],warm_tau1=meta["warm_tau1"],
            warm_tau2=meta["warm_tau2"],
            cold_train_n=meta["cold_train_n"],
            warm_train_n=meta["warm_train_n"],
            lstm_train_n=meta["lstm_windows_n"],
            test_cold_n=int((test.regime=="IF-only").sum()),
            test_warm_n=int((test.regime=="IF+LSTM").sum())))
    return pd.DataFrame(records),pd.DataFrame(details)


def run_v4_shadow_study():
    df=load_source_records()
    metrics,details=evaluate_integrated(df,seeds=(42,),epochs=8)
    return dict(version=VERSION,metrics=metrics,details=details,
        n=len(df),note=("Single declarant-disjoint, retrospective exploratory split "
         "on the previously inspected synthetic data. Genuine warm LSTM and "
         "separate cold IF are trained in memory; V2 live data and DB artifacts "
         "remain untouched. No genuinely independent prospective cohort "
         "has been provided, so no external-validation claim is possible."))
