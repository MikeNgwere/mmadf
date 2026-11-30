"""MMADF V3 operational scoring engine with regime-specific calibration.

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
from src.conditional_calibration import calibrate_regimes, classify_regimes, confusion

MODEL_VERSION = "mmadf-v3-coldstart-2026"
SEQ_LEN = 5
MODEL_FILE = Path(MODEL_DIR) / "mmadf_v3_artifacts.joblib"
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
    # Early first-sequence rows are extremely rare in the later chronological
    # calibration period. Reserve cold-start normal rows BEFORE IF fitting:
    # they never enter the IF fit or IF normalisation. Warm threshold tuning
    # remains in the later chronological calibration period.
    normal = labels.eq(False).to_numpy()
    prefix_normal = (np.arange(n) < cut) & normal
    cold_reference = np.flatnonzero(prefix_normal & (windows[:,0] < 0))
    train_normal = np.flatnonzero(prefix_normal & (windows[:,0] >= 0))
    cal_normal = np.flatnonzero(
        (np.arange(n) >= cut) & (np.arange(n) < cal_end) & normal
    )
    if len(train_normal) < 200 or len(cal_normal) < 100 or len(cold_reference) < 30:
        raise ValueError(
            f"Insufficient normal samples: training={len(train_normal)}, "
            f"warm calibration={len(cal_normal)}, cold reference={len(cold_reference)}"
        )
    scaler = StandardScaler().fit(f[train_normal])
    x = scaler.transform(f)
    detector = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=2)
    detector.fit(x[train_normal])
    raw_if = -detector.score_samples(x)
    normalized_if, if_q = _normalizer(raw_if, raw_if[train_normal])
    # Exclude reference-only cold-start rows from every LSTM fitting window.
    # Otherwise cold calibration records could influence the fitted LSTM.
    cold_reference_set = set(cold_reference.tolist())
    train_window_ids = [
        i for i in train_normal if windows[i, 0] >= 0
        and np.all(windows[i] < cut)
        and not any(j in cold_reference_set for j in windows[i])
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
    # Select hybrid weight ONLY on warm calibration rows. The IF-only cold
    # fallback must not use a hybrid threshold or distort weight selection.
    calibration = np.arange(cut, cal_end)
    cal_warm = cal_normal[np.isfinite(temporal[cal_normal])]
    if len(cal_warm) < 30:
        raise ValueError("Not enough warm normal calibration sequences")
    best=(-1.,.5)
    for weight in (.25,.50,.75,.90):
        weighted=weight*normalized_if+(1-weight)*np.where(np.isfinite(temporal),temporal,0.)
        threshold=float(np.quantile(weighted[cal_warm],.95,method="higher"))
        valid=calibration[np.isfinite(temporal[calibration])
                          & labels.iloc[calibration].notna().to_numpy()]
        truth=labels.iloc[valid].astype(bool).to_numpy()
        pred=weighted[valid]>threshold
        tp=int((pred & truth).sum());fp=int((pred & ~truth).sum())
        fn=int((~pred & truth).sum())
        f1=2*tp/max(2*tp+fp+fn,1)
        if f1>best[0]:
            best=(f1,weight)
    weight=best[1]
    mask=np.zeros(n,dtype=bool)
    mask[cold_reference]=True
    mask[cal_warm]=True
    policy=calibrate_regimes(normalized_if,temporal,mask,weight)
    decisions=classify_regimes(normalized_if,temporal,policy)
    tau1=policy["hybrid_tau1"]
    tau2=policy["hybrid_tau2"]
    if_tau1=policy["if_tau1"]
    if_tau2=policy["if_tau2"]

    # Holdout is strictly excluded from this V3 fit, but has previously been
    # inspected during V2 research. Treat V2/V3 comparisons as exploratory,
    # not as a fresh, untouched confirmatory test.
    evaluation=np.arange(cal_end,n)
    evaluation=evaluation[labels.iloc[evaluation].notna().to_numpy()]
    yy=labels.iloc[evaluation].astype(bool).to_numpy()
    heldout={}
    for label,level in (("level1",1),("level2",2)):
        heldout[label]=confusion(yy,decisions["alert_level"][evaluation]>=level)
    heldout["by_regime"]={}
    for regime in ("IF-only","IF+LSTM"):
        subs=evaluation[decisions["regime"][evaluation]==regime]
        heldout["by_regime"][regime]={
            "level1":confusion(labels.iloc[subs].astype(bool).to_numpy(),
                               decisions["alert_level"][subs]>=1),
            "level2":confusion(labels.iloc[subs].astype(bool).to_numpy(),
                               decisions["alert_level"][subs]>=2)
        }
    from scipy.stats import binomtest
    # Paired comparison against a cold-only IF classifier uses its own
    # calibrated cold threshold. NOT equivalent to prior V2 IF benchmark.
    if_only=normalized_if[evaluation]>if_tau2
    hybrid=decisions["alert_level"][evaluation]>=2
    b=int(((hybrid==yy) & (if_only!=yy)).sum())
    c=int(((if_only==yy) & (hybrid!=yy)).sum())
    heldout["mcnemar_level2_vs_if"]=dict(
        b=b,c=c,exact_p=float(binomtest(min(b,c),b+c,.5).pvalue) if b+c else 1.,
        scope="exploratory_previously_inspected_holdout",
        note="V2 holdout previously inspected; not confirmatory evidence")

    result = dict(
        calibration_policy=policy,
        cold_reference_count=len(cold_reference),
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
                "score_type":"continuous_unbounded","label":"MMADF V3 IF+LSTM cold-start aware",
                "calibration_policy":policy,
                "cold_reference_count":len(cold_reference),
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
    result=classify_regimes(if_scores,temporal,artifacts["calibration_policy"])
    return pd.DataFrame(dict(dec_id=df["dec_id"].astype(int),
                             if_score=if_scores, lstm_score=temporal,
                             ensemble_score=result["score"],
                             alert_level=result["alert_level"],
                             scoring_regime=result["regime"],
                             applied_tau1=result["tau1"],
                             applied_tau2=result["tau2"])), f


def preview_v3():
    """Compute a shadow comparison without touching operational score/alert tables.

    Persist only a versioned frozen model artifact, which is required to keep
    cloud-app restarts from creating non-reproducible fitted models.
    """
    art = load_or_fit()
    df = load_declarations()
    predictions, _ = score_dataframe(df, art)
    return art, df, predictions
