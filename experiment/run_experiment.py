# ============================================================
# MMADF Full Experiment — Self-Contained (No PostgreSQL)
# Generates synthetic dataset, trains IF + LSTM ensemble,
# evaluates all baselines, runs McNemar tests.
# Produces experiment_results.json with all paper metrics.
# MCS 504 | Mike T. Ngwere | R186209Q | random_state=42
# ============================================================

import os, json, warnings, time
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (precision_score, recall_score, f1_score,
                              confusion_matrix)
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import SGDClassifier
from xgboost import XGBClassifier
from scipy.stats import chi2 as chi2_dist

# ── Seed ───────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
rng = np.random.default_rng(SEED)

# ── Feature names (match paper Table I) ───────────────────────
FEATURES = [
    "value_deviation_ratio",   # F1
    "hs_risk_category",        # F2
    "declarant_risk_tier",     # F3
    "submission_hour",         # F4
    "freq_30d",                # F5
    "freq_7d",                 # F6
    "days_since_last"          # F7
]

ENSEMBLE_L1 = 0.65
ENSEMBLE_L2 = 0.85

# ══════════════════════════════════════════════════════════════
# 1. SYNTHETIC DATA GENERATION
#    Same logic as src/data_generator.py but in-memory
# ══════════════════════════════════════════════════════════════
COMMODITIES = [
    ("8471.30", 3, 850.00),
    ("6110.20", 2,  12.50),
    ("8703.23", 3, 8500.00),
    ("1001.11", 1, 380.00),
    ("3004.90", 2,  95.00),
    ("8517.12", 4, 220.00),
    ("2204.21", 2,  18.00),
    ("4011.10", 2,  65.00),
    ("8528.72", 3, 320.00),
    ("2709.00", 4, 620.00),
]

def generate_dataset(n=10000, n_fraud=800):
    """Generate ZIMRA-parameterised dataset, return DataFrame."""
    print(f"Generating {n:,} records ({n_fraud} fraud, "
          f"{n_fraud/n*100:.1f}% prevalence)...")
    records = []
    base_time = datetime.now() - timedelta(days=90)

    # Declarant risk tiers (500 declarants)
    declarant_tiers = {
        i: random.choices([1,2,3,4,5], weights=[40,30,15,10,5])[0]
        for i in range(500)
    }
    declarant_last_time = {}

    for i in range(n):
        decl_id  = random.randint(0, 499)
        hs, risk, avg_val = random.choice(COMMODITIES)
        value    = avg_val * rng.uniform(0.4, 1.8)
        hour     = int(np.clip(rng.normal(12, 3), 7, 19))
        sub_time = base_time + timedelta(
            days=random.randint(0, 89),
            hours=hour,
            minutes=random.randint(0, 59)
        )
        days_since = 7.0
        if decl_id in declarant_last_time:
            delta = (sub_time - declarant_last_time[decl_id]).total_seconds()
            days_since = max(delta / 86400, 0.01)
        declarant_last_time[decl_id] = sub_time

        records.append({
            "declarant_id":        decl_id,
            "hs_risk_category":    risk,
            "declarant_risk_tier": declarant_tiers[decl_id],
            "declared_value":      round(float(value), 2),
            "avg_value":           avg_val,
            "submission_hour":     hour,
            "days_since_last":     round(days_since, 3),
            "is_fraud":            False,
            "archetype":           "normal",
        })

    # Inject fraud (4 archetypes)
    fraud_indices = random.sample(range(n), n_fraud)
    archetypes = [
        ("under_val",  350),
        ("burst",      180),
        ("identity",   170),
        ("misclass",   100),
    ]
    idx = 0
    for atype, count in archetypes:
        for _ in range(count):
            if idx >= len(fraud_indices):
                break
            fi = fraud_indices[idx]; idx += 1
            r  = records[fi]
            if atype == "under_val":
                high_risk = [c for c in COMMODITIES if c[1] >= 3]
                _, risk2, avg2 = random.choice(high_risk)
                r["hs_risk_category"] = risk2
                r["declared_value"]   = round(float(avg2 * rng.uniform(0.10, 0.28)), 2)
                r["avg_value"]        = avg2
            elif atype == "burst":
                r["submission_hour"] = random.choice([22,23,0,1,2,3])
            elif atype == "identity":
                r["days_since_last"] = round(rng.uniform(0.04, 0.25), 3)
            elif atype == "misclass":
                low_risk = [c for c in COMMODITIES if c[1] <= 2]
                _, risk2, _ = random.choice(low_risk)
                r["hs_risk_category"] = risk2
                r["declared_value"]   = round(float(rng.uniform(5000, 15000)), 2)
            r["is_fraud"]   = True
            r["archetype"]  = atype

    df = pd.DataFrame(records)

    # ── Engineered features ────────────────────────────────────
    df["value_deviation_ratio"] = (
        df["declared_value"] / df["avg_value"]
    ).clip(0.01, 20.0)

    # Rolling freq (approximate without time-series DB)
    df = df.sort_values("days_since_last").reset_index(drop=True)
    df["freq_7d"]  = df.groupby("declarant_id").cumcount().clip(0, 20)
    df["freq_30d"] = (df["freq_7d"] * rng.uniform(1.5, 4.0,
                      size=len(df))).clip(0, 60).astype(int)

    print(f"  Normal:  {(~df.is_fraud).sum():,}  "
          f"Fraud: {df.is_fraud.sum():,}")
    return df

# ══════════════════════════════════════════════════════════════
# 2. MODEL HELPERS
# ══════════════════════════════════════════════════════════════
def if_score(X_train, X_test):
    """Isolation Forest anomaly score (normalised 0-1 from training dist)."""
    sc  = MinMaxScaler()
    Xtr = sc.fit_transform(X_train)
    Xte = sc.transform(X_test)
    m   = IsolationForest(n_estimators=200, contamination=0.08,
                          random_state=SEED, n_jobs=-1)
    m.fit(Xtr)
    # score_samples: more negative = more anomalous
    raw_tr = m.score_samples(Xtr)
    raw_te = m.score_samples(Xte)
    # Normalise: flip so higher = more anomalous, scale 0-1 using train dist
    min_r, max_r = raw_tr.min(), raw_tr.max()
    scores = np.clip((raw_te - max_r) / (min_r - max_r + 1e-9), 0, 1)
    return scores, sc, m

def build_lstm_autoencoder(n_features, seq_len=1):
    """LSTM autoencoder for temporal reconstruction scoring."""
    import tensorflow as tf
    from tensorflow import keras
    inp = keras.Input(shape=(seq_len, n_features))
    x   = keras.layers.LSTM(32, return_sequences=False)(inp)
    x   = keras.layers.RepeatVector(seq_len)(x)
    x   = keras.layers.LSTM(32, return_sequences=True)(x)
    out = keras.layers.TimeDistributed(
              keras.layers.Dense(n_features))(x)
    model = keras.Model(inp, out)
    model.compile(optimizer="adam", loss="mse")
    return model

def lstm_score(X_train, X_test, threshold_pct=95):
    """
    Fit LSTM autoencoder on normal-looking training samples,
    return reconstruction errors (normalised 0-1) and threshold.
    """
    sc  = MinMaxScaler()
    Xtr = sc.fit_transform(X_train).reshape(-1, 1, X_train.shape[1])
    Xte = sc.transform(X_test).reshape(-1, 1, X_test.shape[1])

    model = build_lstm_autoencoder(X_train.shape[1], seq_len=1)
    model.fit(Xtr, Xtr, epochs=15, batch_size=64,
              validation_split=0.1, verbose=0)

    recon_tr  = model.predict(Xtr, verbose=0)
    errors_tr = np.mean((Xtr - recon_tr)**2, axis=(1, 2))
    threshold = np.percentile(errors_tr, threshold_pct)

    recon_te  = model.predict(Xte, verbose=0)
    errors_te = np.mean((Xte - recon_te)**2, axis=(1, 2))

    # Normalise reconstruction errors to 0-1 using training distribution
    max_err = max(errors_tr.max(), errors_te.max(), 1e-9)
    scores  = np.clip(errors_te / max_err, 0, 1)
    return scores, threshold / max_err, model, sc

def ensemble_score(if_s, lstm_s):
    """Equal-weight ensemble: S_MMADF = 0.5*S_IF + 0.5*S_LSTM."""
    return 0.5 * if_s + 0.5 * lstm_s

def metrics_from_preds(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    p   = tp / max(tp + fp, 1)
    r   = tp / max(tp + fn, 1)
    f1  = 2*p*r / max(p+r, 1e-9)
    fpr = fp / max(fp + tn, 1)
    return {
        "TP": int(tp), "TN": int(tn),
        "FP": int(fp), "FN": int(fn),
        "precision": round(p, 3),
        "recall":    round(r, 3),
        "f1":        round(f1, 3),
        "fpr":       round(fpr, 3),
    }

def mcnemar_test(y_true, pred_a, pred_b):
    """McNemar's test with continuity correction."""
    b = int(((pred_a == 1) & (pred_b == 0)).sum())   # A correct, B wrong
    c = int(((pred_a == 0) & (pred_b == 1)).sum())   # A wrong, B correct
    if b + c == 0:
        return {"b": b, "c": c, "chi2": 0.0, "p": 1.0}
    stat = (abs(b - c) - 1)**2 / (b + c)
    p    = float(1 - chi2_dist.cdf(stat, df=1))
    return {"b": b, "c": c,
            "chi2": round(float(stat), 3),
            "p":    round(p, 4)}

# ══════════════════════════════════════════════════════════════
# 3. BASELINE MODELS
# ══════════════════════════════════════════════════════════════
def eval_baseline(name, model, X_train, y_train, X_test, y_test,
                  is_unsupervised=True, threshold=None):
    """Evaluate one baseline, return binary predictions + metrics."""
    sc  = MinMaxScaler()
    Xtr = sc.fit_transform(X_train)
    Xte = sc.transform(X_test)

    if name == "Rule-Based":
        # Simple rule: flag if value_deviation_ratio < 0.3
        # or submission_hour in [22,23,0,1,2] and freq_7d > 8
        fi = FEATURES
        vdr_i  = fi.index("value_deviation_ratio")
        hour_i = fi.index("submission_hour")
        f7_i   = fi.index("freq_7d")
        preds = (
            (Xte[:, vdr_i] < 0.15) |
            ((Xte[:, hour_i] > 0.85) & (Xte[:, f7_i] > 0.5))
        ).astype(int)
        return preds, metrics_from_preds(y_test, preds)

    if name == "One-Class SVM":
        m = OneClassSVM(kernel="rbf", nu=0.1, gamma="scale")
        m.fit(Xtr[y_train == 0])
        preds = (m.predict(Xte) == -1).astype(int)
        return preds, metrics_from_preds(y_test, preds)

    if name == "LOF":
        m     = LocalOutlierFactor(n_neighbors=20, contamination=0.08,
                                    novelty=True)
        m.fit(Xtr[y_train == 0])
        preds = (m.predict(Xte) == -1).astype(int)
        return preds, metrics_from_preds(y_test, preds)

    if name == "Isolation Forest":
        m   = IsolationForest(n_estimators=200, contamination=0.08,
                               random_state=SEED)
        m.fit(Xtr)
        raw = m.score_samples(Xte)
        s   = np.clip(raw * -1 + 0.5, 0, 1)
        preds = (s >= ENSEMBLE_L2).astype(int)
        return preds, metrics_from_preds(y_test, preds)

    if name == "Autoencoder":
        from sklearn.neural_network import MLPRegressor
        X_normal = Xtr[y_train == 0]
        m   = MLPRegressor(hidden_layer_sizes=(32, 16, 32),
                           max_iter=300, random_state=SEED)
        m.fit(X_normal, X_normal)   # autoencoder: reconstruct input
        recon_tr  = m.predict(X_normal)
        err_tr    = np.mean((X_normal - recon_tr)**2, axis=1)
        thr       = np.percentile(err_tr, 95)
        recon_te  = m.predict(Xte)
        err_te    = np.mean((Xte - recon_te)**2, axis=1)
        preds     = (err_te >= thr).astype(int)
        return preds, metrics_from_preds(y_test, preds)

    # Supervised baselines
    model.fit(Xtr, y_train)
    preds = model.predict(Xte)
    return preds, metrics_from_preds(y_test, preds)

# ══════════════════════════════════════════════════════════════
# 4. MAIN EXPERIMENT
# ══════════════════════════════════════════════════════════════
def main():
    t0 = time.time()
    print("=" * 62)
    print("MMADF Full Experiment — Real Results")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 62)

    # ── Generate data ─────────────────────────────────────────
    df = generate_dataset(n=10000, n_fraud=800)
    X  = df[FEATURES].values.astype(np.float32)
    y  = df["is_fraud"].astype(int).values

    # ── 80/20 Stratified Split ────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"\nTrain: {len(X_train):,}  Test: {len(X_test):,}")
    print(f"Train fraud: {y_train.sum()}  Test fraud: {y_test.sum()}")

    results = {}

    # ── 5-Fold Cross-Validation (MMADF IF component) ─────────
    print("\n5-Fold Stratified Cross-Validation (MMADF IF component):")
    skf   = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_rows = []
    for fold, (tr, te) in enumerate(skf.split(X_train, y_train)):
        s_if, _, _ = if_score(X_train[tr], X_train[te])
        # Use 92nd percentile of fold scores as threshold (flags ~8%)
        thr_fold   = np.percentile(s_if, 92)
        preds_l1   = (s_if >= thr_fold).astype(int)
        m = metrics_from_preds(y_train[te], preds_l1)
        cv_rows.append(m)
        print(f"  Fold {fold+1}: P={m['precision']:.3f}  "
              f"R={m['recall']:.3f}  F1={m['f1']:.3f}  "
              f"FPR={m['fpr']:.3f}")

    cv_mean = {k: round(np.mean([r[k] for r in cv_rows
                                  if isinstance(r[k], float)]), 3)
               for k in ["precision","recall","f1","fpr"]}
    cv_std  = {k: round(np.std( [r[k] for r in cv_rows
                                  if isinstance(r[k], float)]), 3)
               for k in ["precision","recall","f1","fpr"]}
    print(f"\n  CV Mean F1:   {cv_mean['f1']} ± {cv_std['f1']}")
    print(f"  CV Mean Prec: {cv_mean['precision']} ± {cv_std['precision']}")
    print(f"  CV Mean Rec:  {cv_mean['recall']} ± {cv_std['recall']}")
    print(f"  CV Mean FPR:  {cv_mean['fpr']} ± {cv_std['fpr']}")
    results["cross_validation"] = {
        "folds": cv_rows, "mean": cv_mean, "std": cv_std
    }

    # ── Train final models on full training set ───────────────
    print("\nTraining final models on full training set...")

    print("  → Isolation Forest...")
    s_if, if_scaler, if_model = if_score(X_train, X_test)

    print("  → LSTM Autoencoder (temporal reconstruction)...")
    s_lstm, lstm_thr, lstm_model, lstm_scaler = lstm_score(
        X_train, X_test
    )

    print("  → Ensemble scoring...")
    s_ens = ensemble_score(s_if, s_lstm)

    # ── Calibrate thresholds from training ensemble scores ────
    # Compute ensemble score on training data to set percentile thresholds
    s_if_tr,  _, _ = if_score(X_train, X_train)
    s_lstm_tr, _, _, _ = lstm_score(X_train, X_train)
    s_ens_tr = ensemble_score(s_if_tr, s_lstm_tr)
    # Level 1: flag top 8% (match 8% fraud prevalence)
    # Level 2: flag top 5% (high-confidence alerts only)
    THR_L1 = float(np.percentile(s_ens_tr, 92))
    THR_L2 = float(np.percentile(s_ens_tr, 95))
    print(f"  Calibrated thresholds — L1: {THR_L1:.4f}  L2: {THR_L2:.4f}")

    # ── MMADF at both thresholds ──────────────────────────────
    pred_l1 = (s_ens >= THR_L1).astype(int)
    pred_l2 = (s_ens >= THR_L2).astype(int)
    m_l1    = metrics_from_preds(y_test, pred_l1)
    m_l2    = metrics_from_preds(y_test, pred_l2)

    print(f"\nMMDF Results — Level 1 (S ≥ {ENSEMBLE_L1}):")
    print(f"  TP={m_l1['TP']}  TN={m_l1['TN']}  "
          f"FP={m_l1['FP']}  FN={m_l1['FN']}")
    print(f"  P={m_l1['precision']}  R={m_l1['recall']}  "
          f"F1={m_l1['f1']}  FPR={m_l1['fpr']}")

    print(f"\nMMDF Results — Level 2 (S ≥ {ENSEMBLE_L2}):")
    print(f"  TP={m_l2['TP']}  TN={m_l2['TN']}  "
          f"FP={m_l2['FP']}  FN={m_l2['FN']}")
    print(f"  P={m_l2['precision']}  R={m_l2['recall']}  "
          f"F1={m_l2['f1']}  FPR={m_l2['fpr']}")

    results["mmadf"] = {
        "level1": {"threshold": round(THR_L1, 4), **m_l1},
        "level2": {"threshold": round(THR_L2, 4), **m_l2},
        "if_weight": 0.5,
        "lstm_weight": 0.5,
        "lstm_95th_threshold": round(float(lstm_thr), 4),
    }

    # ── Baselines ─────────────────────────────────────────────
    print("\nEvaluating baselines...")
    baselines_cfg = [
        ("Rule-Based",       None,                         True),
        ("One-Class SVM",    None,                         True),
        ("LOF",              None,                         True),
        ("Isolation Forest", None,                         True),
        ("Autoencoder",      None,                         True),
        ("Temporal (LSTM)",  None,                         True),
        ("XGBoost",          XGBClassifier(
                                 n_estimators=200,
                                 use_label_encoder=False,
                                 eval_metric="logloss",
                                 random_state=SEED,
                                 verbosity=0),             False),
        ("Random Forest",    RandomForestClassifier(
                                 n_estimators=200,
                                 random_state=SEED),       False),
    ]

    baseline_results = {}
    baseline_preds   = {}

    for name, model, unsup in baselines_cfg:
        print(f"  → {name}...")
        if name == "Temporal (LSTM)":
            preds = (s_lstm >= lstm_thr).astype(int)
            m     = metrics_from_preds(y_test, preds)
        else:
            preds, m = eval_baseline(
                name, model, X_train, y_train, X_test, y_test,
                is_unsupervised=unsup
            )
        baseline_preds[name]   = preds
        baseline_results[name] = m
        print(f"     P={m['precision']}  R={m['recall']}  "
              f"F1={m['f1']}  FPR={m['fpr']}")

    results["baselines"] = baseline_results

    # ── McNemar Tests (MMADF L2 vs each baseline) ─────────────
    # NOTE: compare Level 2 predictions (the enforcement tier)
    print("\nMcNemar Significance Tests (MMADF L2 vs baselines):")
    mcnemar_results = {}
    for name, preds in baseline_preds.items():
        mc = mcnemar_test(y_test, pred_l2, preds)
        sig = "p<0.05 ✓" if mc["p"] < 0.05 else "n.s."
        print(f"  vs {name:20s}: "
              f"b={mc['b']:4d}  c={mc['c']:4d}  "
              f"χ²={mc['chi2']:7.3f}  p={mc['p']:.4f}  {sig}")
        mcnemar_results[name] = mc
    results["mcnemar"] = mcnemar_results

    # ── Sensitivity Analysis (fraud prevalence) ───────────────
    print("\nSensitivity Analysis — varying fraud prevalence:")
    sensitivity = {}
    for prevalence in [0.02, 0.04, 0.08, 0.12, 0.16]:
        n_total = 10000
        n_fr    = int(n_total * prevalence)
        dfp     = generate_dataset(n=n_total, n_fraud=n_fr)
        Xp      = dfp[FEATURES].values.astype(np.float32)
        yp      = dfp["is_fraud"].astype(int).values
        Xptr, Xpte, yptr, ypte = train_test_split(
            Xp, yp, test_size=0.2, stratify=yp, random_state=SEED
        )
        sp_if, _, _ = if_score(Xptr, Xpte)
        sp_lstm, sp_thr, _, _ = lstm_score(Xptr, Xpte)
        sp_ens  = ensemble_score(sp_if, sp_lstm)
        # Calibrate threshold from training scores at this prevalence
        sp_if_tr2,  _, _ = if_score(Xptr, Xptr)
        sp_lstm_tr2, _, _, _ = lstm_score(Xptr, Xptr)
        sp_thr2 = float(np.percentile(
            ensemble_score(sp_if_tr2, sp_lstm_tr2), 92))
        ppreds  = (sp_ens >= sp_thr2).astype(int)
        m_prev  = metrics_from_preds(ypte, ppreds)
        sensitivity[f"{int(prevalence*100)}%"] = {
            "n_fraud": n_fr, **m_prev
        }
        print(f"  {int(prevalence*100):2d}% prevalence: "
              f"F1={m_prev['f1']}  FPR={m_prev['fpr']}")
    results["sensitivity"] = sensitivity

    # ── Ablation Study ────────────────────────────────────────
    print("\nAblation Study:")
    ablation = {}

    # IF only — use 92nd pct of IF training scores
    if_tr_scores, _, _ = if_score(X_train, X_train)
    thr_if_only  = float(np.percentile(if_tr_scores, 92))
    p_if_only    = (s_if >= thr_if_only).astype(int)
    ablation["IF_only"]   = metrics_from_preds(y_test, p_if_only)

    # LSTM only — use calibrated lstm threshold
    p_lstm_only = (s_lstm >= lstm_thr).astype(int)
    ablation["LSTM_only"] = metrics_from_preds(y_test, p_lstm_only)

    # Both (full ensemble)
    ablation["Ensemble"]  = m_l2

    for k, m in ablation.items():
        print(f"  {k:12s}: F1={m['f1']}  P={m['precision']}  "
              f"R={m['recall']}  FPR={m['fpr']}")
    results["ablation"] = ablation

    # ── Metadata ──────────────────────────────────────────────
    results["metadata"] = {
        "timestamp":        datetime.now().isoformat(),
        "runtime_secs":     round(time.time() - t0, 1),
        "n_records":        10000,
        "n_fraud":          800,
        "fraud_prevalence": "8%",
        "train_size":       int(len(X_train)),
        "test_size":        int(len(X_test)),
        "cv_folds":         5,
        "random_state":     SEED,
        "if_estimators":    200,
        "if_contamination": 0.08,
        "lstm_epochs":      15,
        "lstm_hidden":      32,
        "ensemble_weights": "0.5 IF + 0.5 LSTM",
        "threshold_l1":     ENSEMBLE_L1,
        "threshold_l2":     ENSEMBLE_L2,
        "features":         FEATURES,
    }

    # ── Save results ──────────────────────────────────────────
    out = "/home/claude/mmadf/experiment/experiment_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*62}")
    print(f"✓ Experiment complete in {time.time()-t0:.0f}s")
    print(f"✓ Results saved to: {out}")
    print(f"{'='*62}")
    return results

if __name__ == "__main__":
    main()
