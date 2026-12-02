"""MMADF V4.2: supervised calibration-only model/policy selection study.

Research shadow ONLY: trained neutralized-risk V4 warm IF/LSTM, selection among
LSTM and fixed-weight hybrid using LABELLED calibration declarants, strictly
unseen group-disjoint evaluation. Alerts satisfy L2 subset L1 even when
different component models are selected at each level. Not external validation.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.conditional_calibration import confusion
from src.v4_integrated_shadow import train_integrated
from src.v31_coldstart import load_source_records
from src.v32_coldstart import paired_interval

VERSION="mmadf-v42-calibration-policy-shadow-2026"
SEED=42
QUANTILES=(.88,.90,.92,.94,.95,.96,.97,.98,.99,1.)
BUDGETS={"L1":.10,"L2":.05}
ARMS=("LSTM-only","IF+LSTM")
BASELINE_NAMES=("LSTM-only baseline","IF+LSTM baseline")


def _valid_arrays(normal_scores,all_scores,y):
    scores=np.asarray(all_scores,dtype=float)
    normal=np.asarray(normal_scores,dtype=float)
    truth=np.asarray(y,dtype=bool)
    if scores.ndim!=1 or normal.ndim!=1 or len(scores)!=len(truth):
        raise ValueError("Calibration arrays require matching 1-D shapes")
    if min(len(normal),len(scores))<30 or truth.sum()<2:
        raise ValueError("Insufficient normal and fraud calibration observations")
    if not (np.isfinite(normal).all() and np.isfinite(scores).all()):
        raise ValueError("Nonfinite calibration scores")
    return normal,scores,truth


def choose_calibration_policy(scores,cal_index,cal_normal,cal_truth,tiers=BUDGETS):
    """Select tier/model/quantile using labels from calibration groups ONLY.

    Candidate cutoffs based on NORMAL-ONLY calibration; labels of all
    calibration declarations tune F1 under NORMAL calibration FPR budgets.
    Test labels cannot enter this function. Deterministic tie-breaking
    favours smaller FPR then fewer alerts, then model/threshold lexically.
    """
    valid={}
    cidx=np.asarray(cal_index,dtype=int)
    norm_idx=np.asarray(cal_normal,dtype=int)
    y=np.asarray(cal_truth,dtype=bool)
    if len(cidx)!=len(y):
        raise ValueError("Calibration index and truth mismatch")
    if not np.isin(norm_idx,cidx).all():
        raise ValueError("Normal calibration rows must belong to calibration")
    if not np.array_equal(np.sort(norm_idx),
                           np.sort(cidx[~y])):
        raise ValueError("Normal reference must match legitimate calibration labels")
    for arm in ARMS:
        normal,allscore,truth=_valid_arrays(
            np.asarray(scores[arm])[norm_idx],
            np.asarray(scores[arm])[cidx],y)
        valid[arm]=(normal,allscore,truth)
    candidates=[]
    choices={}
    for tier,budget in tiers.items():
        selection=[]
        for arm in ARMS:
            normal,allscore,truth=valid[arm]
            for q in QUANTILES:
                cutoff=float(np.quantile(normal,q,method="higher"))
                ref_fpr=float(np.mean(normal>cutoff))
                if ref_fpr>budget+1e-12:
                    continue
                result=confusion(truth,allscore>cutoff)
                record=dict(tier=tier,arm=arm,quantile=float(q),cutoff=cutoff,
                    budget=float(budget),calibration_fpr=ref_fpr,**result)
                candidates.append(record)
                selection.append(record)
        if not selection:
            raise ValueError(f"No candidates meet calibration FPR cap for {tier}")
        best=sorted(selection,key=lambda r:(
            -r["f1"],r["calibration_fpr"],r["fp"],r["arm"],r["cutoff"]))[0]
        choices[tier]=best
    return choices,pd.DataFrame(candidates)


def nested_alerts(scores,choices,index):
    """L2 requires BOTH chosen L2 detection and the chosen L1 detection."""
    index=np.asarray(index,dtype=int)
    if not np.array_equal(np.unique(index),np.sort(index)):
        raise ValueError("Evaluation indices must be unique and sorted")
    l1=choices["L1"]
    l2=choices["L2"]
    flag1=np.asarray(scores[l1["arm"]])[index]>l1["cutoff"]
    flag2=(np.asarray(scores[l2["arm"]])[index]>l2["cutoff"]) & flag1
    level=np.where(flag2,2,np.where(flag1,1,0))
    return level


def evaluate_v42(df,seed=SEED,epochs=8,bootstrap_reps=150):
    """One explicit seed; candidate policies never chosen on held-out truth."""
    frame=df.sort_values(["submission_time","dec_id"]).reset_index(drop=True)
    scored,meta,test=train_integrated(
        frame,seed=int(seed),epochs=epochs,risk_features_mode="neutralized")
    group=frame.declarant_id.to_numpy()
    all_regimes=scored.regime.to_numpy()
    warm_test=test[all_regimes[test]=="IF+LSTM"]
    cal_group=np.isin(group,meta["calibration_groups"])
    labelled=frame.is_fraud_confirmed.notna().to_numpy()
    warm_cal=np.flatnonzero(cal_group & labelled & (all_regimes=="IF+LSTM"))
    cal_y=frame.is_fraud_confirmed.iloc[warm_cal].astype(bool).to_numpy()
    normal_cal=warm_cal[~cal_y]
    if len(warm_test)<30:
        raise ValueError("Insufficient warm test records")
    test_y=frame.is_fraud_confirmed.iloc[warm_test].astype(bool).to_numpy()
    # The same frozen neutralized LSTM/IF model supplies all candidate scores.
    scores={
        "LSTM-only":np.asarray(meta["warm_lstm_all"],dtype=float),
        "IF+LSTM":np.asarray(scored.score.to_numpy(),dtype=float),
    }
    choices,candidates=choose_calibration_policy(
        scores,warm_cal,normal_cal,cal_y)
    chosen=nested_alerts(scores,choices,warm_test)
    if not np.all((chosen>=2)<=(chosen>=1)):
        raise AssertionError("Level-2 alert must imply level-1 alert")
    predictions={"V4.2 calibration-selected":chosen}
    for arm in ARMS:
        cal_norm=scores[arm][normal_cal]
        t1=float(np.quantile(cal_norm,.90,method="higher"))
        t2=float(np.quantile(cal_norm,.95,method="higher"))
        test_score=scores[arm][warm_test]
        level=np.where(test_score>t2,2,np.where(test_score>t1,1,0))
        predictions[arm+" baseline"]=level
    metrics=[]
    diagnostics=[]
    for name,pred in predictions.items():
        for tier,n in (("L1",1),("L2",2)):
            m=confusion(test_y,pred>=n)
            metrics.append(dict(version=VERSION,seed=int(seed),
                model=name,tier=tier,calibration_mode="neutralized",
                n_warm_test=len(warm_test),
                test_declarants=len(meta["evaluation_groups"]),
                alerts_per_100=100*int((pred>=n).sum())/len(pred),
                target_fpr=BUDGETS[tier],
                exceeds_reference_target=m["fpr"]>BUDGETS[tier],
                **m))
    for tier,n in (("L1",1),("L2",2)):
        selected=chosen>=n
        baseline=predictions["LSTM-only baseline"]>=n
        ci=paired_interval(
            test_y,group[warm_test],selected,baseline,
            int(seed)*10+n,n_boot=int(bootstrap_reps))
        a,b=confusion(test_y,selected),confusion(test_y,baseline)
        diagnostics.append(dict(seed=int(seed),tier=tier,
            selected_arm=choices[tier]["arm"],
            selected_quantile=choices[tier]["quantile"],
            selected_cutoff=choices[tier]["cutoff"],
            selected_cal_fpr=choices[tier]["calibration_fpr"],
            delta_f1=a["f1"]-b["f1"],delta_recall=a["recall"]-b["recall"],
            delta_fpr=a["fpr"]-b["fpr"],**ci))
    distribution=[]
    for arm in ARMS:
        cal=scores[arm][normal_cal]
        tested=scores[arm][warm_test]
        distribution.append(dict(seed=int(seed),arm=arm,
            calibration_normal_n=len(cal),test_n=len(tested),
            calibration_p50=float(np.quantile(cal,.50)),
            calibration_p95=float(np.quantile(cal,.95)),
            test_p50=float(np.quantile(tested,.50)),
            test_p95=float(np.quantile(tested,.95)),
            test_p95_to_calibration_p95=(
                float(np.quantile(tested,.95))/max(
                    abs(float(np.quantile(cal,.95))),1e-9)),
            note="Marginal score-shift indicator, not causal or proof of drift"))
    return dict(version=VERSION,metrics=pd.DataFrame(metrics),
        selection=pd.DataFrame(diagnostics),
        candidates=candidates,
        distribution=pd.DataFrame(distribution),
        n_test=len(warm_test),test_declarants=len(meta["evaluation_groups"]),
        note=("Exploratory and retrospectively reused synthetic records. "
              "Calibration fraud labels choose the V4.2 model and cutoff; "
              "test fraud labels only evaluate frozen choices. "
              "L2 is nested within L1 (intersection), including when "
              "different models are chosen. No operational DB writes, "
              "external validation or deployment promotion."))


def run_v42_study():
    return evaluate_v42(load_source_records())
