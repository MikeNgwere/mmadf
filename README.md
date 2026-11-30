# MMADF — Multi-Model Anomaly Detection Framework

**AI-Driven Database Anomaly Detection for Fraud Prevention: A Hybrid Machine Learning Framework for Relational Transaction Systems**

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-336791)](https://www.postgresql.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0-black)](https://flask.palletsprojects.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30-FF4B4B)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-Academic-lightgrey)](#license)

> **MMADF V2 implementation note (30 November 2026).** The live-scoring-v2 branch replaces the legacy statistical temporal profile with a genuine PyTorch LSTM, fixes causal transaction features, removes score clipping, calibrates thresholds, and calculates descriptive F1/FPR directly from versioned PostgreSQL scores. Historical figures in earlier releases/accepted manuscript were not validated by this operational system and must not be reused as V2 results. On first execution, V2 trains and stores a frozen model in Supabase, computes a sealed chronological holdout, and only then scores new or selected records. **Until the branch is merged and the deployed Streamlit app is tested, V2 is not live.**

---

## 📋 Overview

MMADF is a database-resident hybrid anomaly detection framework that embeds AI-driven fraud detection directly within a relational database, eliminating the external ETL pipelines that introduce latency and discard temporal context in conventional fraud detection systems.

The framework combines **Isolation Forest** point anomaly detection with **temporal sequence reconstruction**, computing all fraud-detection features natively using PostgreSQL window functions and materialised views — no external data warehousing required.

> **Database Engineering Gap Addressed:** Relational transaction databases lack native AI-driven anomaly detection capability. Detection is currently performed externally, losing the temporal relational context that is demonstrably the strongest predictor of fraudulent behaviour. MMADF closes this gap.

---

## 🎓 Academic Context

| Field | Detail |
|---|---|
| **Author** | Mike Ngwere |
| **Student Number** | R186209Q |
| **Course** | MCS 504 — Database Engineering |
| **Institution** | University of Zimbabwe, Department of Computer Science |
| **Semester** | Semester I, 2026 |

---

## 📊 Verified Metrics

The operational model now reports precision, recall, F1-score, and FPR using the current `anomaly_scores` model version and confirmed fraud labels. Its first fit reserves a chronological training prefix (60%), calibration partition (20%), and sealed holdout (20%). A paired exact McNemar test compares MMADF Level 2 and calibrated IF on that holdout. Live Performance labels in-sample diagnostic metrics separately and does not interpret them as independent validation. **No universal statistical superiority is claimed.**

## 🏗 System Architecture

MMADF implements a **five-layer detection pipeline** across a **four-tier deployment**:

### Detection Layers
1. **Data Ingestion & Schema** — 8-table normalised PostgreSQL schema
2. **Feature Engineering** — 7 features computed via SQL window functions
3. **Isolation Forest** — Point anomaly detection (`n_estimators=200`, `contamination=0.05`)
4. **Temporal Sequence Detection** — 15-step per-entity reconstruction model
5. **Ensemble + SHAP Alert Engine** — Combined scoring with explainability

### Deployment Tiers
```
┌─────────────────────────────────────────┐
│   Streamlit Dashboard (Tier 4)           │
│   Monitoring · Alerts · Research Tab     │
└──────────────────┬────────────────────────┘
                    │
┌──────────────────┴────────────────────────┐
│   Flask REST API (Tier 3)                │
│   8 endpoints · Authentication            │
└──────────────────┬────────────────────────┘
                    │
┌──────────────────┴────────────────────────┐
│   Python ML Pipeline (Tier 2)            │
│   scikit-learn · Isolation Forest         │
│   Temporal reconstruction · SHAP          │
└──────────────────┬────────────────────────┘
                    │
┌──────────────────┴────────────────────────┐
│   PostgreSQL 15 (Tier 1)                 │
│   8 tables · RLS · pgaudit · pgcrypto    │
│   Window functions · Materialised views   │
└─────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
mmadf_prototype/
├── api/
│   └── app.py                 # Flask REST API (8 endpoints)
├── dashboard/
│   └── dashboard.py            # Streamlit monitoring dashboard
├── src/
│   ├── config.py                # DB configuration, thresholds
│   ├── data_generator.py        # Synthetic transaction generator
│   ├── feature_extractor.py     # SQL window-function features
│   ├── isolation_forest.py      # IF training/scoring
│   ├── lstm_model.py            # Temporal sequence model
│   └── ensemble.py              # Ensemble scoring + alert engine
├── sql/
│   └── 01_schema.sql            # Database schema (8 tables)
├── models/                      # Trained model artefacts (not tracked)
├── eval_pipeline.py             # Reproducible evaluation script
├── requirements.txt             # Python dependencies
└── README.md
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.10+
- PostgreSQL 15+
- pip / virtualenv

### Setup

```bash
# Clone repository
git clone https://github.com/MikeNgwere/mmadf.git
cd mmadf

# Create virtual environment
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up PostgreSQL database
sudo service postgresql start
createdb mmadf_db
psql -d mmadf_db -f sql/01_schema.sql
```

### Configure Database Connection

Edit `src/config.py` with your PostgreSQL credentials:

```python
DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "mmadf_db",
    "user": "postgres",
    "password": "your_password"
}
```

---

## 🚀 Running the System

The system requires **three components** running concurrently.

### Terminal 1 — Flask API
```bash
source venv/bin/activate
python3 api/app.py
```
Runs on `http://localhost:5001`

### Terminal 2 — Streamlit Dashboard
```bash
source venv/bin/activate
streamlit run dashboard/dashboard.py --server.port 8502 --server.address 0.0.0.0
```
Runs on `http://localhost:8502`

### Terminal 3 — Database / Data Generation
```bash
sudo service postgresql start

# First-time setup only — generate synthetic data and train models
python3 src/data_generator.py
python3 src/isolation_forest.py
python3 src/lstm_model.py
python3 src/ensemble.py
```

---

## 🔑 Default Credentials

| Role | Username | Password |
|---|---|---|
| Admin | `admin` | `Admin@ZIMRA2026!` |
| Officer | `officer1` | `Officer@ZIMRA2026!` |
| Viewer | `viewer1` | `Viewer@ZIMRA2026!` |

> ⚠️ Change these before any production or public deployment.

---

## 🧪 Reproducing Operational V2 Results

Install `requirements.txt` (includes CPU-only PyTorch), configure `DB_HOST`, `DB_USER`, `DB_NAME`, and `DB_PASSWORD` in the **server environment**, and run `streamlit run dashboard/dashboard.py`. Choose **Detection → Run MMADF V2 Detection Cycle**. The first run trains the frozen IF and genuine LSTM on the existing historical dataset, calibrates two alert tiers, computes a sealed chronological holdout, and persists the model binary/metadata to `mmadf_model_artifacts`. Scoring writes the current version to `anomaly_scores` and archives overwritten legacy scores and alert states to `mmadf_score_history` and `mmadf_alert_history`. **Submit → Submit & Score** then processes each new declaration directly, with no separate evaluation import. Existing Model Performance displays version-specific metrics and the holdout test results.

Output formulae: IF score `-score_samples(X)`; temporal score = MSE of LSTM sequence reconstruction; each component normalised using normal-training median and 95th percentile; hybrid `alpha * z_IF + (1-alpha) * z_LSTM`, falling back to IF when insufficient entity history; alerts use strict `>` comparisons against calibrated 10%/5% normal-calibration FPR budgets. Scores are not calibrated probabilities and can fall outside 0–1.

This is **on-submit and on-batch real-time scoring**, not a background streaming service. Any externally inserted data still requires running a detection batch or adding a separately deployed worker. Independent real-world validation is not yet available.

## 📐 Database Schema Highlights

| Table | Purpose |
|---|---|
| `declarations` | Core transaction records |
| `declarants` | Entity / customer registry |
| `commodities` | Product / HS code risk classification |
| `anomaly_scores` | IF, temporal, and ensemble scores |
| `alerts` | Level 1/2 alerts with SHAP explanations |
| `audit_log` | Tamper-evident audit trail (pgaudit) |
| `value_baselines` *(materialised view)* | 90-day rolling commodity value medians |

### Example Feature Engineering (SQL Window Function)

```sql
-- 30-day transaction frequency per entity, computed natively
COUNT(*) OVER (
    PARTITION BY declarant_id
    ORDER BY submission_time
    RANGE BETWEEN INTERVAL '30 days' PRECEDING AND CURRENT ROW
) AS freq_30d
```

---

## 🔍 Fraud Archetypes Detected

Derived from STRIDE threat modelling applied to relational transaction systems:

| Archetype | STRIDE Category | Primary Detector |
|---|---|---|
| Value Under-Declaration | Tampering | Isolation Forest |
| Temporal Burst Activity | Spoofing | Temporal Model |
| Entity Identity Reuse | Spoofing + Elevation of Privilege | Ensemble |
| Product Code Misclassification | Tampering | Isolation Forest |

---

## 📈 Model Performance Summary

Do not use the historical figures from legacy `experiment_results.json` as current performance. In the deployed V2 system, performance is computed from versioned PostgreSQL scores. A sealed chronological holdout is calculated when the operational model is first trained and stored with its artifact metadata. It is independent of weight and threshold selection. Metrics will be available after the V2 batch is initiated.

## 🌍 Deployment

For cloud deployment guidance (Streamlit Community Cloud, Render, Supabase), see [`DEPLOYMENT.md`](DEPLOYMENT.md).

**Recommended free-tier stack:**
- Frontend: Streamlit Community Cloud
- Backend API: Render
- Database: Supabase (PostgreSQL)

---

## 📚 Citation

```
Ngwere, M.T. (2026) AI-Driven Database Anomaly Detection for Fraud 
Prevention: A Hybrid Machine Learning Framework for Relational 
Transaction Systems. MCS 504 Database Engineering, University of 
Zimbabwe, Harare.
```

---

## ⚠️ Limitations

- Evaluation conducted entirely on **synthetic data** due to confidentiality restrictions on real fraud-labelled transaction datasets
- Single-domain parameterisation (customs declarations); cross-domain validation (banking, insurance) is future work
- No live operational deployment validation has been conducted

See Chapter 4 (Results and Discussion) and Chapter 5 (Recommendations) of the accompanying research paper for full discussion.

---

## 📄 License

This project was developed for academic purposes as part of MCS 504 — Database Engineering at the University of Zimbabwe. Not licensed for commercial use without permission.

---

## 👤 Contact

**Mike Ngwere**
R186209Q | University of Zimbabwe
Department of Computer Science
+263 782 568 399
