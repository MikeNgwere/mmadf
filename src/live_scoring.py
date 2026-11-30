"""MMADF V2 operational scoring engine.

Database transactions -> causal feature vectors -> fitted Isolation Forest and
genuine PyTorch LSTM autoencoder -> calibrated score -> versioned DB alerts.
It does NOT use archived evaluation CSVs or read fraud labels at prediction time.
"""
from __future__ import annotations

from bisect import insort
from functools import lru_cache
import io
from pathlib import Path
import math
import os

import joblib
import numpy as np
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values, Json
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.config import DB_CONFIG, FEATURES, MODEL_DIR

MODEL_VERSION = "mmadf-v2-lstm-2026"
SEQ_LEN = 5
MODEL_FILE = Path(MODEL_DIR) / "mmadf_v2_artifacts.joblib"
SEED = 42


def _connection():
    return psycopg2.connect(**DB_CONFIG)


def load_declarations():
    """Fetch ALL history first. Never filter before computing temporal features."""
    with _connection() as conn:
        df = pd.read_sql_query("""
            SELECT d.dec_id, d.declarant_id, d.hs_code, d.origin_country,
                   d.declared_value_usd, d.submission_time,
                   d.is_fraud_confirmed,
                   COALESCE(c.risk_category,3) AS hs_risk_category,
                   COALESCE(r.risk_tier,3) AS declarant_risk_tier
            FROM declarations d
            LEFT JOIN commodities c ON c.hs_code=d.hs_code
            LEFT JOIN declarants r ON r.declarant_id=d.declarant_id
            ORDER BY d.submission_time, d.dec_id
        """, conn)
    if df.empty:
        raise ValueError("No declarations in the database")
    df["submission_time"] = pd.to_datetime(df["submission_time"], errors="raise")
    df["declared_value_usd"] = pd.to_numeric(df["declared_value_usd"], errors="raise")
    df = df.sort_values(["submission_time", "dec_id"]).reset_index(drop=True)
    if not df["dec_id"].is_unique:
        raise ValueError("Duplicate declaration IDs")
    return df


def causal_features(df):
    """All features use current or earlier records only, never later declarations."""
    n = len(df)
    f = np.empty((n, 7), dtype=np.float64)
    f[:, 1] = df["hs_risk_category"].to_numpy(dtype=float)
    f[:, 2] = df["declarant_risk_tier"].to_numpy(dtype=float)
    f[:, 3] = df["submission_time"].dt.hour.to_numpy(dtype=float)
    f[:, 4:6] = 1.
    f[:, 6] = 30.
    windows = np.full((n, SEQ_LEN), -1, dtype=np.int64)
    # Construct history within declarant; sorting by (submission_time, dec_id)
    # establishes deterministic sequence order for tied timestamps.
    for _, g in df.groupby("declarant_id", sort=False):
        ix = g.index.to_numpy()
        days = (g["submission_time"].astype("int64") / 86400e9).to_numpy()
        for j, i in enumerate(ix):
            f[i, 4] = j + 1 - np.searchsorted(days[:j+1], days[j]-30, side="left")
            f[i, 5] = j + 1 - np.searchsorted(days[:j+1], days[j]-7, side="left")
            f[i, 6] = max(0., days[j] - days[j-1]) if j else 30.
            if j >= SEQ_LEN-1:
                windows[i] = ix[j-SEQ_LEN+1:j+1]
    # Previous-transaction value baselines; no full-data materialized median.
    by_pair, by_hs = {}, {}
    for i, r in enumerate(df.itertuples(index=False)):
        pair = (str(r.hs_code), str(r.origin_country).strip())
        hs = str(r.hs_code)
        history = by_pair.get(pair) or by_hs.get(hs)
        baseline = float(np.median(history)) if history else float(r.declared_value_usd)
        f[i, 0] = float(r.declared_value_usd)/baseline if baseline > 0 else 1.
        insort(by_pair.setdefault(pair, []), float(r.declared_value_usd))
        insort(by_hs.setdefault(hs, []), float(r.declared_value_usd))
    f = np.nan_to_num(f, nan=1., posinf=1.e6, neginf=0.)
    return f, windows


def _normalizer(raw, reference):
    q50, q95 = np.quantile(np.asarray(reference, dtype=float), [.50, .95])
    return (np.asarray(raw, dtype=float) - q50) / max(float(q95-q50), 1.e-9), (float(q50), float(q95))


def _norm_apply(raw, q):
    return (np.asarray(raw, dtype=float) - q[0]) / max(q[1]-q[0], 1.e-9)


def _torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError(
            "Genuine LSTM scoring requires PyTorch; install the pinned CPU build"
        ) from exc
    torch.set_num_threads(2)
    return torch, nn


def _lstm_class():
    torch, nn = _torch()
    class SequenceAutoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.LSTM(len(FEATURES), 16, batch_first=True)
            self.dec = nn.LSTM(16, 16, batch_first=True)
            self.out = nn.Linear(16, len(FEATURES))
        def forward(self, x):
            _, (hidden, _) = self.enc(x)
            repeated = hidden[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
            seq, _ = self.dec(repeated)
            return self.out(seq)
    return SequenceAutoencoder


def _lstm_errors(model, windows, x, chunk=256):
    torch, _ = _torch()
    result = np.full(len(x), np.nan, dtype=float)
    valid = np.flatnonzero(windows[:, 0] >= 0)
    model.eval()
    with torch.no_grad():
        for chunk_idx in np.array_split(valid, max(1, math.ceil(len(valid)/chunk))):
            if len(chunk_idx) == 0:
                continue
            z = torch.tensor(x[windows[chunk_idx]], dtype=torch.float32)
            pred = model(z)
            result[chunk_idx] = ((pred-z)**2).mean(dim=(1, 2)).cpu().numpy()
    return result


def fit_artifacts(df, f, windows):
    """Train on chronological normal prefix; calibrate on later partition."""
    torch, _ = _torch()
    n = len(df)
    if n < 500:
        raise ValueError("At least 500 transactions required for calibrated training")
    cut, cal_end = int(n*.60), int(n*.80)
    labels = df["is_fraud_confirmed"]
    train_normal = np.flatnonzero((np.arange(n) < cut) & labels.eq(False).to_numpy())
    cal_normal = np.flatnonzero(
        (np.arange(n) >= cut) & (np.arange(n) < cal_end) & labels.eq(False).to_numpy()
    )
    if len(train_normal) < 200 or len(cal_normal) < 100:
        raise ValueError("Insufficient confirmed legitimate samples for calibration")
    scaler = StandardScaler().fit(f[train_normal])
    x = scaler.transform(f)
    detector = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=2)
    detector.fit(x[train_normal])
    raw_if = -detector.score_samples(x)
    normalized_if, if_q = _normalizer(raw_if, raw_if[train_normal])
    train_window_ids = [
        i for i in train_normal if windows[i, 0] >= 0
        and np.all(windows[i] < cut)
        and labels.iloc[windows[i]].eq(False).all()
    ]
    if len(train_window_ids) < 30:
        raise ValueError("Insufficient confirmed normal temporal windows")
    torch.manual_seed(SEED)
    net = _lstm_class()()
    data = torch.tensor(x[windows[train_window_ids]], dtype=torch.float32)
    optimizer = torch.optim.Adam(net.parameters(), lr=.001)
    net.train()
    for _ in range(15):
        for batch in data[torch.randperm(len(data))].split(128):
            optimizer.zero_grad()
            loss = ((net(batch)-batch)**2).mean()
            loss.backward()
            optimizer.step()
    errors = _lstm_errors(net, windows, x)
    normal_errors = errors[train_window_ids]
    _, temporal_q = _normalizer(normal_errors, normal_errors)
    temporal = _norm_apply(errors, temporal_q)
    calibration = np.arange(cut, cal_end)
    # All models use the SAME calibrated score and distinct two alert budgets.
    # Choose weight by calibration F1. This is model selection, not an
    # independent performance evaluation.
    best = (-1., .5, None)
    for weight in (.25, .50, .75, .90):
        scores = np.where(np.isfinite(temporal),
                          weight*normalized_if+(1-weight)*temporal, normalized_if)
        normal = scores[cal_normal]
        threshold = float(np.quantile(normal, .95, method="higher"))
        valid_label = labels.iloc[calibration].notna().to_numpy()
        predicted = scores[calibration][valid_label] > threshold
        truth = labels.iloc[calibration].to_numpy()[valid_label].astype(bool)
        tp = int((predicted & truth).sum())
        fp = int((predicted & ~truth).sum())
        fn = int((~predicted & truth).sum())
        f1 = 2*tp/max(2*tp+fp+fn, 1)
        if f1 > best[0]:
            best = (f1, weight, scores)
    weight, scores = best[1], best[2]
    tau1 = float(np.quantile(scores[cal_normal], .90, method="higher"))
    tau2 = float(np.quantile(scores[cal_normal], .95, method="higher"))
    if not tau2 >= tau1:
        raise ValueError("Incorrect calibrated threshold ordering")
    # Independent IF-only cutoffs support paired live diagnostic comparisons.
    if_tau1 = float(np.quantile(normalized_if[cal_normal], .90, method="higher"))
    if_tau2 = float(np.quantile(normalized_if[cal_normal], .95, method="higher"))
    # One sealed chronological holdout from the SAME operational model build.
    # Never optimise weights or thresholds using this final 20% partition.
    evaluation = np.arange(cal_end,n)
    evaluation = evaluation[labels.iloc[evaluation].notna().to_numpy()]
    yy = labels.iloc[evaluation].astype(bool).to_numpy()
    heldout = {}
    for name, cutoff in (("level1",tau1),("level2",tau2)):
        pred = scores[evaluation] > cutoff
        tp=int((pred & yy).sum()); fp=int((pred & ~yy).sum())
        tn=int((~pred & ~yy).sum()); fn=int((~pred & yy).sum())
        heldout[name] = dict(n=int(len(yy)),tp=tp,fp=fp,tn=tn,fn=fn,
            precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),
            f1=2*tp/max(2*tp+fp+fn,1),fpr=fp/max(fp+tn,1))
    from scipy.stats import binomtest
    if_only=normalized_if[evaluation]>if_tau2
    hybrid=scores[evaluation]>tau2
    b=int(((hybrid==yy) & (if_only!=yy)).sum())
    c=int(((if_only==yy) & (hybrid!=yy)).sum())
    heldout["mcnemar_level2_vs_if"] = dict(b=b,c=c,
        exact_p=float(binomtest(min(b,c),b+c,.5).pvalue) if b+c else 1.,
        scope="paired_correctness_sealed_holdout",
        note="No Holm adjustment; single pre-specified comparison")

    result = dict(
        if_tau1=if_tau1, if_tau2=if_tau2,
        version=MODEL_VERSION, scaler=scaler, if_model=detector,
        lstm_state={k:v.cpu() for k,v in net.state_dict().items()},
        if_quantiles=if_q, temporal_quantiles=temporal_q,
        if_weight=weight, tau1=tau1, tau2=tau2,
        train_cutoff_dec_id=int(df.iloc[cut-1]["dec_id"]),
        training_sample_count=int(len(train_normal)),
        calibration_sample_count=int(len(cal_normal)),
        features=list(FEATURES), sequence_length=SEQ_LEN
    )
    # Persist in PostgreSQL, not only ephemeral Streamlit Cloud filesystem.
    buffer = io.BytesIO()
    joblib.dump(result, buffer)
    with _connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO public.mmadf_model_artifacts
                    (model_version,artifact,metadata)
                VALUES (%s,%s,%s)
                ON CONFLICT(model_version) DO NOTHING
                RETURNING model_version
            """, (MODEL_VERSION, psycopg2.Binary(buffer.getvalue()), Json({
                "tau1":tau1,"tau2":tau2,"if_tau1":if_tau1,"if_tau2":if_tau2,
                "if_weight":weight,"training_normal":len(train_normal),
                "calibration_normal":len(cal_normal),"sequence_length":SEQ_LEN,
                "score_type":"continuous_unbounded","label":"MMADF V2 LSTM",
                "training_end_dec_id":int(df.iloc[cut-1]["dec_id"]),
                "sealed_holdout":heldout
            })))
            inserted = cur.fetchone()
            if not inserted:
                cur.execute("SELECT artifact FROM public.mmadf_model_artifacts WHERE model_version=%s", (MODEL_VERSION,))
                return joblib.load(io.BytesIO(bytes(cur.fetchone()[0])))
    return result


@lru_cache(maxsize=1)
def load_or_fit():
    with _connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT artifact FROM public.mmadf_model_artifacts WHERE model_version=%s", (MODEL_VERSION,))
            row = cur.fetchone()
    if row is not None:
        artifact = joblib.load(io.BytesIO(bytes(row[0])))
        if (artifact.get("version") == MODEL_VERSION
                and artifact.get("features") == FEATURES
                and artifact.get("sequence_length") == SEQ_LEN):
            return artifact
        raise ValueError("Incompatible persisted model artifact; do not mix score versions")
    df = load_declarations()
    f, windows = causal_features(df)
    return fit_artifacts(df, f, windows)


def score_dataframe(df, artifacts):
    """Score all transactions using frozen model, with no label in inference."""
    f, windows = causal_features(df)
    x = artifacts["scaler"].transform(f)
    raw = -artifacts["if_model"].score_samples(x)
    if_scores = _norm_apply(raw, artifacts["if_quantiles"])
    torch, _ = _torch()
    model = _lstm_class()()
    model.load_state_dict(artifacts["lstm_state"])
    errors = _lstm_errors(model, windows, x)
    temporal = _norm_apply(errors, artifacts["temporal_quantiles"])
    weight = artifacts["if_weight"]
    hybrid = np.where(np.isfinite(temporal),
                      weight*if_scores+(1-weight)*temporal, if_scores)
    levels = np.where(hybrid > artifacts["tau2"], 2,
                      np.where(hybrid > artifacts["tau1"], 1, 0))
    return pd.DataFrame(dict(dec_id=df["dec_id"].astype(int),
                             if_score=if_scores, lstm_score=temporal,
                             ensemble_score=hybrid, alert_level=levels)), f


def _fraud_rule(f):
    if f[0] < .35 and f[1] >= 3: return "under_valuation"
    if (f[3] >= 22 or f[3] < 4) and f[5] > 10: return "temporal_burst"
    if f[6] < .3 and f[2] >= 3: return "identity_reuse"
    if f[1] <= 2 and f[0] > 3: return "tariff_misclass"
    return "unknown_pattern"


def run_detection_cycle(batch_size=500, dec_ids=None, force=False, verbose=False):
    """Score new/legacy rows and persist operational results atomically.

    Caller should only invoke on an explicit admin/author action. This does not
    claim a scheduled background worker or production event streaming.
    """
    art = load_or_fit()
    df = load_declarations()
    results, f = score_dataframe(df, art)
    with _connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT dec_id, model_version FROM anomaly_scores")
            versions = dict(cur.fetchall())
    if dec_ids is not None:
        ids = set(map(int, dec_ids))
        targets = results.loc[results["dec_id"].isin(ids)]
        if targets.empty or len(targets) != len(ids):
            raise ValueError("Requested transaction ID was not found")
    else:
        targets = results.loc[
            [force or versions.get(int(i)) != MODEL_VERSION
             for i in results["dec_id"]]
        ].head(int(batch_size))
    if targets.empty:
        return {"scored":0,"alerts_l1":0,"alerts_l2":0,"version":MODEL_VERSION,
                "tau1":art["tau1"],"tau2":art["tau2"],"details":[]}
    details = []
    # Never silently alter existing historical fraud confirmation labels.
    with _connection() as conn:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(53762891)")
                for i, r in targets.iterrows():
                    dec_id = int(r.dec_id)
                    score = float(r.ensemble_score)
                    lvl = int(r.alert_level)
                    temporal = float(r.lstm_score) if np.isfinite(r.lstm_score) else None
                    fv = {feature:float(value) for feature,value in zip(FEATURES,f[i])}
                    # Archive historical alert state before updating its linked score.
                    cur.execute("""
                        INSERT INTO public.mmadf_alert_history
                        (alert_id, previous_model_version, dec_id, alert_level,
                         fraud_type_predicted, feature_contribution,
                         triggered_at, resolved, was_true_positive)
                        SELECT a.alert_id, s.model_version, a.dec_id, a.alert_level,
                               a.fraud_type_predicted, a.feature_contribution,
                               a.triggered_at, a.resolved, a.was_true_positive
                        FROM alerts a JOIN anomaly_scores s ON s.score_id=a.score_id
                        WHERE a.dec_id=%s AND s.model_version IS DISTINCT FROM %s
                        ON CONFLICT (alert_id,previous_model_version) DO NOTHING
                    """, (dec_id, MODEL_VERSION))
                    cur.execute("""
                        INSERT INTO public.mmadf_score_history
                        (dec_id, previous_model_version, if_score, lstm_score,
                         ensemble_score, scored_at, feature_vector)
                        SELECT dec_id, model_version, if_score, lstm_score,
                               ensemble_score, scored_at, feature_vector
                        FROM anomaly_scores
                        WHERE dec_id=%s AND model_version IS DISTINCT FROM %s
                        ON CONFLICT (dec_id, previous_model_version) DO NOTHING
                    """, (dec_id, MODEL_VERSION))
                    cur.execute("""
                        INSERT INTO anomaly_scores
                        (dec_id,if_score,lstm_score,ensemble_score,feature_vector,model_version)
                        VALUES (%s,%s,%s,%s,%s,%s)
                        ON CONFLICT (dec_id) DO UPDATE
                        SET if_score=EXCLUDED.if_score,
                            lstm_score=EXCLUDED.lstm_score,
                            ensemble_score=EXCLUDED.ensemble_score,
                            feature_vector=EXCLUDED.feature_vector,
                            model_version=EXCLUDED.model_version,
                            scored_at=NOW()
                        RETURNING score_id
                    """, (dec_id,float(r.if_score),temporal,score,Json(fv),MODEL_VERSION))
                    score_id=cur.fetchone()[0]
                    # Update only unresolved alert associated with this declaration.
                    cur.execute("""
                        SELECT alert_id FROM alerts
                        WHERE dec_id=%s AND resolved=FALSE
                        ORDER BY triggered_at DESC LIMIT 1
                    """, (dec_id,))
                    prior = cur.fetchone()
                    if lvl:
                        fraud_type = _fraud_rule(f[i])
                        if prior:
                            cur.execute("""
                                UPDATE alerts SET score_id=%s,alert_level=%s,
                                fraud_type_predicted=%s,
                                feature_contribution=NULL,triggered_at=NOW()
                                WHERE alert_id=%s
                            """, (score_id,lvl,fraud_type,prior[0]))
                        else:
                            cur.execute("""
                                INSERT INTO alerts
                                (dec_id,score_id,alert_level,fraud_type_predicted)
                                VALUES(%s,%s,%s,%s)
                            """,(dec_id,score_id,lvl,fraud_type))
                        if lvl==2:
                            cur.execute("UPDATE declarations SET status='flagged' WHERE dec_id=%s", (dec_id,))
                    elif prior:
                        # Retain historical alert for audit; mark resolved is a human action.
                        # The current classification is shown by the V2 score, not stale alert.
                        pass
                    details.append(dict(dec_id=dec_id,if_score=float(r.if_score),
                                        lstm_score=temporal,ensemble_score=score,
                                        alert_level=lvl))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    return dict(scored=len(details),
                alerts_l1=sum(v["alert_level"]==1 for v in details),
                alerts_l2=sum(v["alert_level"]==2 for v in details),
                version=MODEL_VERSION,tau1=art["tau1"],tau2=art["tau2"],
                if_weight=art["if_weight"],details=details)
