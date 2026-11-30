"""MMADF V3.2 cold-start evaluation, read-only and declarant-disjoint."""
from bisect import insort
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from src.live_scoring import causal_features
from src.conditional_calibration import confusion
from src.v31_coldstart import SEEDS, _cold_mask

VERSION="mmadf-v32-cold-if-2026"


def isolated_history_features(df, training_ids):
    """Same original seven features; commodity medians use past TRAINING IDs only."""
    feat,_=causal_features(df)
    allowed=set(training_ids)
    pairs,commodities=defaultdict(list),defaultdict(list)
    for i,row in enumerate(df.itertuples(index=False)):
        hs=str(row.hs_code)
        pair=(hs,str(row.origin_country).strip())
        prior=pairs[pair] if pairs[pair] else commodities[hs]
        amount=float(row.declared_value_usd)
        baseline=float(np.median(prior)) if prior else amount
        feat[i,0]=amount/baseline if baseline>0 else 1.
        if row.declarant_id in allowed:
            insort(pairs[pair],amount)
            insort(commodities[hs],amount)
    if not np.isfinite(feat).all():
        raise ValueError("Nonfinite features")
    return feat


def split_groups(df,seed):
    ids=np.random.default_rng(seed).permutation(sorted(df.declarant_id.unique()))
    if len(ids)<50:
        raise ValueError("At least 50 declarants required")
    n1,n2=int(len(ids)*.70),int(len(ids)*.85)
    a,b,c=ids[:n1],ids[n1:n2],ids[n2:]
    assert not(set(a)&set(b) or set(a)&set(c) or set(b)&set(c))
    return a,b,c


def if_scores(features,train,seed):
    scaler=StandardScaler().fit(features[train])
    x=scaler.transform(features)
    detector=IsolationForest(n_estimators=200,contamination="auto",
                             random_state=int(seed),n_jobs=2).fit(x[train])
    return -detector.score_samples(x)


def paired_interval(y,ids,a,b,seed,n_boot=400):
    y,a,b=np.asarray(y,bool),np.asarray(a,bool),np.asarray(b,bool)
    distinct,inv=np.unique(ids,return_inverse=True)
    rng=np.random.default_rng(seed)
    delta=[]
    for _ in range(n_boot):
        draws=rng.integers(len(distinct),size=len(distinct))
        weights=np.bincount(draws,minlength=len(distinct))[inv]
        def stats(pred):
            tp=weights[pred & y].sum();fp=weights[pred & ~y].sum()
            tn=weights[~pred & ~y].sum();fn=weights[~pred & y].sum()
            return [2*tp/max(2*tp+fp+fn,1),tp/max(tp+fn,1),
                    fp/max(fp+tn,1)]
        delta.append(np.subtract(stats(a),stats(b)))
    ci=np.quantile(delta,[.025,.975],axis=0)
    return dict(f1_low=float(ci[0,0]),f1_high=float(ci[1,0]),
                recall_low=float(ci[0,1]),recall_high=float(ci[1,1]),
                fpr_low=float(ci[0,2]),fpr_high=float(ci[1,2]))


def evaluate(df,seeds=SEEDS):
    df=df.sort_values(["submission_time","dec_id"]).reset_index(drop=True)
    if not df.dec_id.is_unique:
        raise ValueError("Duplicate declaration ID")
    ids=df.declarant_id.to_numpy()
    normal=df.is_fraud_confirmed.eq(False).to_numpy()
    labelled=df.is_fraud_confirmed.notna().to_numpy()
    cold=_cold_mask(df)
    original,_=causal_features(df)
    metrics,paired=[],[]
    for seed in seeds:
        train_g,cal_g,test_g=split_groups(df,int(seed))
        train=np.isin(ids,train_g)
        cold_train=np.flatnonzero(train & normal & cold)
        warm_train=np.flatnonzero(train & normal & ~cold)
        calibration=np.flatnonzero(np.isin(ids,cal_g)&normal&cold)
        test=np.flatnonzero(np.isin(ids,test_g)&labelled&cold)
        if min(map(len,[cold_train,warm_train,calibration,test]))<30:
            raise ValueError("Insufficient per-group records")
        corrected=isolated_history_features(df,train_g)
        yy=df.is_fraud_confirmed.iloc[test].astype(bool).to_numpy()
        arms={"V3.1 warm-fit 7F":(original,warm_train),
              "V3.1 cold-fit 7F":(original,cold_train),
              "V3.2 isolated cold-fit 7F":(corrected,cold_train)}
        predictions={}
        for name,(features,rows) in arms.items():
            scores=if_scores(features,rows,seed)
            for tier,q in (("L1",.90),("L2",.95)):
                threshold=float(np.quantile(scores[calibration],q,method="higher"))
                pred=scores[test]>threshold
                predictions[name,tier]=pred
                metrics.append(dict(seed=int(seed),model=name,tier=tier,
                    train_declarants=len(train_g),cal_declarants=len(cal_g),
                    test_declarants=len(test_g),threshold=threshold,
                    **confusion(yy,pred)))
        for tier in ("L1","L2"):
            winner=predictions["V3.2 isolated cold-fit 7F",tier]
            for comparator in ("V3.1 warm-fit 7F","V3.1 cold-fit 7F"):
                baseline=predictions[comparator,tier]
                a,b=confusion(yy,winner),confusion(yy,baseline)
                paired.append(dict(seed=int(seed),tier=tier,
                    comparator=comparator,delta_f1=a["f1"]-b["f1"],
                    delta_recall=a["recall"]-b["recall"],
                    delta_fpr=a["fpr"]-b["fpr"],
                    **paired_interval(yy,ids[test],winner,baseline,
                                      int(seed)*10+int(tier=="L2"))))
    return pd.DataFrame(metrics),pd.DataFrame(paired)


def run_v32_study():
    from src.v31_coldstart import load_source_records
    df=load_source_records()
    metrics,paired=evaluate(df)
    summary=(metrics.groupby(["model","tier"],as_index=False)
        .agg(splits=("seed","nunique"),mean_f1=("f1","mean"),
             mean_precision=("precision","mean"),
             mean_recall=("recall","mean"),mean_fpr=("fpr","mean")))
    return dict(version=VERSION,summary=summary,metrics=metrics,
                paired=paired,n=len(df),
                note="Exploratory repeated disjoint-entity study on previously inspected synthetic data. No operational writes or evidence of external generalisation.")
