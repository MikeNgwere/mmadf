"""MMADF V3.1: repeated declarant-disjoint cold-start study (read-only).

Three controlled arms:
  old7_warm: V3 baseline seven features, IF fitted to established history;
  old7_cold: same features, IF fitted to cold-start records;
  safe10_cold: only currently observable transaction attributes, fitted cold.

The repeated group splits overlap across seeds. They are exploratory robustness
checks, NOT independent confirmation or proof of a production-model improvement.
No fraud labels are used as predictors or to select thresholds on test entities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.conditional_calibration import confusion
from src.live_scoring import causal_features, load_declarations

SEEDS = (11, 23, 42, 57, 101)
ARMS = ("old7_warm", "old7_cold", "safe10_cold")
COLD_LIMIT = 4  # <5 transactions, so no genuine five-step LSTM context
FOREST_TREES = 120


def cold_safe_features(df):
    """Leakage-resistant cold feature set: only current declaration fields.

    No lifetime frequencies, data-derived commodity means, future transactions,
    or confirmed fraud label. Weight is optional and marked when missing.
    """
    value = pd.to_numeric(df["declared_value_usd"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(value).all() or (value < 0).any():
        raise ValueError("Declared values must be finite and non-negative")
    if "declared_weight_kg" in df.columns:
        weight = pd.to_numeric(df["declared_weight_kg"], errors="coerce").to_numpy(dtype=float)
    else:
        weight = np.full(len(df), np.nan)
    known_weight = np.isfinite(weight) & (weight > 0)
    weight_ok = np.where(known_weight, weight, 1.)
    unit = np.where(known_weight, value / weight_ok, 0.)
    times = pd.to_datetime(df["submission_time"], errors="raise")
    hour = times.dt.hour.to_numpy(dtype=float)
    weekday = times.dt.dayofweek.to_numpy(dtype=float)
    columns = [
        np.log1p(value),
        np.log1p(np.where(known_weight, weight, 0.)),
        np.log1p(unit),
        pd.to_numeric(df["hs_risk_category"], errors="raise").to_numpy(dtype=float),
        pd.to_numeric(df["declarant_risk_tier"], errors="raise").to_numpy(dtype=float),
        np.sin(2*np.pi*hour/24.),
        np.cos(2*np.pi*hour/24.),
        np.sin(2*np.pi*weekday/7.),
        np.cos(2*np.pi*weekday/7.),
        (~known_weight).astype(float),
    ]
    out = np.column_stack(columns)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite values in cold-only features")
    return out


def _cold_mask(df):
    # The input is canonical chronological ascending (time then dec_id).
    return (df.groupby("declarant_id", sort=False).cumcount().to_numpy() < COLD_LIMIT)


def _model_scores(features, train_index, seed):
    # The identical model hyperparameters are applied to all arms.
    scale = StandardScaler().fit(features[train_index])
    x = scale.transform(features)
    detector = IsolationForest(
        n_estimators=FOREST_TREES,
        random_state=int(seed),
        n_jobs=2,
        contamination="auto",
    ).fit(x[train_index])
    return -detector.score_samples(x)


def _thresholds(values, calib_ids):
    ref = values[calib_ids]
    if len(ref) < 30 or not np.isfinite(ref).all():
        raise ValueError("Insufficient clean reference samples for percentile calibration")
    return (float(np.quantile(ref, .90, method="higher")),
            float(np.quantile(ref, .95, method="higher")))


def _group_bootstrap(predictions, y, groups, seed, repetitions=500):
    """Resample declarant IDs, not correlated transaction rows."""
    groups = np.asarray(groups)
    unique, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(repetitions):
        pick = rng.integers(0, len(unique), size=len(unique))
        multiplicity = np.bincount(pick, minlength=len(unique))
        weights = multiplicity[inv]
        p = predictions
        tp = int(weights[(p==1)&(y==1)].sum())
        fp = int(weights[(p==1)&(y==0)].sum())
        fn = int(weights[(p==0)&(y==1)].sum())
        tn = int(weights[(p==0)&(y==0)].sum())
        vals.append((2*tp/max(2*tp+fp+fn, 1),
                     tp/max(tp+fn, 1),
                     fp/max(fp+tn, 1)))
    ci = np.quantile(np.asarray(vals), (.025,.975), axis=0)
    return {
        "f1_low":float(ci[0,0]), "f1_high":float(ci[1,0]),
        "recall_low":float(ci[0,1]), "recall_high":float(ci[1,1]),
        "fpr_low":float(ci[0,2]), "fpr_high":float(ci[1,2]),
    }


def run_repeated_cold_validation(df, seeds=SEEDS, trees=FOREST_TREES):
    if trees != FOREST_TREES:
        raise ValueError("Forest tree count is fixed in this pre-defined experiment")
    if not df["dec_id"].is_unique:
        raise ValueError("Duplicate declaration IDs")
    if not df["submission_time"].is_monotonic_increasing:
        raise ValueError("Input records must be in chronological order")
    groups = np.asarray(sorted(df.declarant_id.unique()))
    if len(groups) < 50:
        raise ValueError("At least fifty declarants required for disjoint splits")
    cold = _cold_mask(df)
    historical, _ = causal_features(df)
    cold_safe = cold_safe_features(df)
    entity = df.declarant_id.to_numpy()
    normal = df.is_fraud_confirmed.eq(False).to_numpy()
    labelled = df.is_fraud_confirmed.notna().to_numpy()
    records = []
    for seed in seeds:
        rng=np.random.default_rng(int(seed))
        shuffled=rng.permutation(groups)
        ntrain=int(.70*len(groups))
        ncal=int(.15*len(groups))
        train_g=shuffled[:ntrain]
        cal_g=shuffled[ntrain:ntrain+ncal]
        test_g=shuffled[ntrain+ncal:]
        assert not (set(train_g)&set(cal_g) or set(train_g)&set(test_g) or set(cal_g)&set(test_g))
        training_group = np.isin(entity, train_g)
        training_cold = np.flatnonzero(training_group & normal & cold)
        training_warm = np.flatnonzero(training_group & normal & ~cold)
        cal = np.flatnonzero(np.isin(entity, cal_g) & normal & cold)
        test = np.flatnonzero(np.isin(entity, test_g) & labelled & cold)
        if min(len(training_cold), len(training_warm), len(cal), len(test)) < 30:
            raise ValueError("Split lacks sufficient cold, warm, calibration, or test examples")
        y=df.is_fraud_confirmed.iloc[test].astype(bool).to_numpy()
        sample_groups=entity[test]
        for arm in ARMS:
            if arm=="old7_warm":
                features, fit_idx = historical, training_warm
            elif arm=="old7_cold":
                features, fit_idx = historical, training_cold
            else:
                features, fit_idx = cold_safe, training_cold
            scores=_model_scores(features, fit_idx, seed)
            t1,t2=_thresholds(scores,cal)
            for tier, threshold in (("L1",t1),("L2",t2)):
                prediction = scores[test] > threshold
                m = confusion(y,prediction)
                ci = _group_bootstrap(prediction.astype(int), y.astype(int),
                                      sample_groups,int(seed)*100+int(tier=="L2"))
                records.append(dict(
                    seed=int(seed), model=arm, tier=tier,
                    train_declarants=len(train_g),
                    calibrate_declarants=len(cal_g),test_declarants=len(test_g),
                    train_normals=len(fit_idx),calibration_normals=len(cal),
                    threshold=threshold,**m,**ci,
                ))
    return pd.DataFrame.from_records(records)


def summarize_repeated(df):
    """Report mean metrics across repeated overlapping splits, not pooled p-values."""
    summary = (df.groupby(["model","tier"],as_index=False)
               .agg(n_splits=("seed","nunique"),
                    mean_f1=("f1","mean"),
                    mean_precision=("precision","mean"),
                    mean_recall=("recall","mean"),
                    mean_fpr=("fpr","mean"),
                    min_f1=("f1","min"),max_f1=("f1","max")))
    return summary


def load_source_records():
    """Read only, with current weight and canonical chronological sort."""
    df = load_declarations()
    # No destructive operations or production scoring. Weight is never a label.
    import psycopg2
    from src.config import DB_CONFIG
    with psycopg2.connect(**DB_CONFIG) as conn:
        weights = pd.read_sql_query(
            "SELECT dec_id,declared_weight_kg FROM public.declarations", conn)
    df = df.merge(weights,on="dec_id",how="left",validate="one_to_one")
    return df.sort_values(["submission_time","dec_id"]).reset_index(drop=True)


def run_v31_study():
    df=load_source_records()
    runs=run_repeated_cold_validation(df)
    return {"runs":runs, "summary":summarize_repeated(runs),
            "scope":"Exploratory repeated entity-disjoint splits; no training on test entities; not live V3 deployment",
            "sample_count":len(df),
            "features":"Current-transaction-only cold features; no cross-entity commodity baseline",
            "disclaimer":"No improvement or significance claim without new prospective data"}
