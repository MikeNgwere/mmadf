"""MMADF V3.4 cost-sensitive, capacity-constrained cold-start study.

Exploratory research only. Score model/held-out declarants identical across
policies. Model and thresholds fitted exclusively on training/calibration
declarants; evaluation labels only calculate retrospective metrics.
Costs are dimensionless, hypothetical FN-to-FP ratios, NOT USD losses.
No writes to operational scoring or alerts.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.v32_coldstart import isolated_history_features, split_groups, if_scores
from src.v31_coldstart import SEEDS, _cold_mask, load_source_records
from src.v33_robust_calibration import group_robust_threshold
from src.conditional_calibration import confusion

VERSION="mmadf-v34-cost-sensitive-study"
COST_RATIOS=(5,10,20,50)
BUDGETS={"L1":.10,"L2":.05}
POLICIES=("V3.2 percentile","V3.3 group-bootstrap","V3.4 cost-sensitive")
# Candidate cutoffs are determined by *normal* calibration scores only.
CANDIDATE_QUANTILES=np.linspace(.50,1.,51)


def _candidate_thresholds(normal_scores):
    vals=np.asarray(normal_scores,dtype=float)
    if len(vals)<30 or not np.isfinite(vals).all():
        raise ValueError("Not enough finite normal calibration scores")
    candidates={float(np.quantile(vals,q,method="higher"))
                for q in CANDIDATE_QUANTILES}
    return sorted(candidates)


def select_cost_threshold(calibration_scores, labels, max_fpr, ratio):
    """Minimise FP + ratio*FN on calibration labels within an FPR budget.

    Uses a fixed candidate set and strict greater-than decision. Test labels
    do not appear here. Calibration fraud outcomes *are* used for selection;
    therefore, report only test-fold performance for generalisation.
    """
    score=np.asarray(calibration_scores,dtype=float)
    y=np.asarray(labels)
    if score.ndim!=1 or y.shape!=score.shape:
        raise ValueError("Mismatched calibration arrays")
    if not np.isfinite(score).all():
        raise ValueError("Non-finite calibration scores")
    if pd.isna(y).any():
        raise ValueError("Calibration labels must be known")
    truth=np.asarray(y,dtype=bool)
    if int((~truth).sum())<30 or int(truth.sum())<2:
        raise ValueError("Insufficient calibration normal/fraud labels")
    if not 0<max_fpr<1 or ratio<=0 or not np.isfinite(ratio):
        raise ValueError("Invalid cost ratio or FPR budget")
    candidates=_candidate_thresholds(score[~truth])
    feasible=[]
    for cutoff in candidates:
        pred=score>cutoff
        stats=confusion(truth,pred)
        if stats["fpr"] <= max_fpr+1.e-12:
            loss=stats["fp"]+float(ratio)*stats["fn"]
            feasible.append((loss,stats["fp"],-stats["tp"],cutoff,stats))
    if not feasible:
        raise ValueError("No threshold satisfies calibration FPR budget")
    # Stable predeclared tie-break: fewer false alerts, then more true alerts.
    best=min(feasible,key=lambda r:r[:4])
    return dict(threshold=best[3],calibration_loss=best[0],
                calibration_fpr=best[4]["fpr"],
                calibration_recall=best[4]["recall"],
                calibration_tp=best[4]["tp"],
                calibration_fp=best[4]["fp"],
                calibration_fn=best[4]["fn"])


def _normal_percentile(score, normal_index, fpr_budget):
    return float(np.quantile(score[normal_index],1.-fpr_budget,method="higher"))


def evaluate_v34(df,seeds=SEEDS,ratios=COST_RATIOS,bootstrap_reps=150):
    """Evaluate preselected policies on untouched declarants within each split.

    Repeated seeds reuse entities across folds; use means descriptively only.
    This dataset was previously inspected in V3.1–V3.3, so not confirmatory.
    """
    df=df.sort_values(["submission_time","dec_id"]).reset_index(drop=True)
    if not df.dec_id.is_unique:
        raise ValueError("Duplicate declaration IDs")
    ids=df.declarant_id.to_numpy()
    good=df.is_fraud_confirmed.eq(False).to_numpy()
    labelled=df.is_fraud_confirmed.notna().to_numpy()
    cold=_cold_mask(df)
    records=[]
    thresholds=[]
    for seed in seeds:
        train_g,cal_g,test_g=split_groups(df,int(seed))
        train=np.flatnonzero(np.isin(ids,train_g)&good&cold)
        cal_all=np.flatnonzero(np.isin(ids,cal_g)&labelled&cold)
        cal_normal=np.flatnonzero(np.isin(ids,cal_g)&good&cold)
        test=np.flatnonzero(np.isin(ids,test_g)&labelled&cold)
        if min(map(len,(train,cal_normal,cal_all,test)))<30:
            raise ValueError("Not enough disjoint-group labelled examples")
        if not df.is_fraud_confirmed.iloc[cal_all].eq(True).any():
            raise ValueError("No calibration fraud examples")
        features=isolated_history_features(df,train_g)
        scores=if_scores(features,train,int(seed))
        test_truth=df.is_fraud_confirmed.iloc[test].astype(bool).to_numpy()
        cal_truth=df.is_fraud_confirmed.iloc[cal_all].astype(bool).to_numpy()
        for ratio in ratios:
            previous={}
            for tier,budget in BUDGETS.items():
                row_base=_normal_percentile(scores,cal_normal,budget)
                robust=group_robust_threshold(
                    scores[cal_normal],ids[cal_normal],budget,
                    seed+9000+int(tier=="L2"),repetitions=bootstrap_reps)["threshold"]
                optim=select_cost_threshold(scores[cal_all],cal_truth,budget,ratio)
                candidates={
                    "V3.2 percentile":row_base,
                    "V3.3 group-bootstrap":robust,
                    "V3.4 cost-sensitive":optim["threshold"],
                }
                # Nest L2 alerts within L1 for each policy.
                for name,cutoff in candidates.items():
                    if tier=="L2":
                        cutoff=max(cutoff,previous[name])
                    else:
                        previous[name]=cutoff
                    truth_pred=scores[test]>cutoff
                    metrics=confusion(test_truth,truth_pred)
                    # Costs are per 100 held-out cold-start declarations.
                    loss=metrics["fp"]+float(ratio)*metrics["fn"]
                    records.append(dict(seed=int(seed),ratio=int(ratio),
                        model=name,tier=tier,budget=budget,
                        n_train=len(train),n_calibration=len(cal_all),
                        n_test=len(test),test_declarants=len(test_g),
                        threshold=float(cutoff),
                        alerts_per_100=100*(metrics["tp"]+metrics["fp"])/len(test),
                        cost_per_100=100*loss/len(test),**metrics))
                    thresholds.append(dict(seed=int(seed),ratio=int(ratio),
                        model=name,tier=tier,threshold=float(cutoff),
                        cal_fpr=float(np.mean(scores[cal_normal]>cutoff)),
                        cal_recall=float(np.mean(scores[cal_all][cal_truth]>cutoff)),
                        cost_ratio_definition="FN:FP"))
    return pd.DataFrame(records),pd.DataFrame(thresholds)


def summarize_costs(metrics):
    return (metrics.groupby(["ratio","model","tier"],as_index=False)
        .agg(splits=("seed","nunique"),
             mean_cost_per_100=("cost_per_100","mean"),
             mean_alerts_per_100=("alerts_per_100","mean"),
             mean_recall=("recall","mean"),
             mean_fpr=("fpr","mean"),
             mean_f1=("f1","mean"),
             mean_precision=("precision","mean")))


def run_v34_study():
    data=load_source_records()
    metrics,calibration=evaluate_v34(data)
    return dict(version=VERSION,metrics=metrics,
                calibration=calibration,summary=summarize_costs(metrics),
                ratios=COST_RATIOS,n=len(data),
                note=("All costs hypothetical units: FP cost=1 and missed "
                      "fraud cost=5/10/20/50. Test labels used only for "
                      "evaluation; assumptions are not verified duty losses. "
                      "Overlapping group splits on previously examined synthetic "
                      "records are exploratory, not independent validation. "
                      "Live V2 is unchanged."))
