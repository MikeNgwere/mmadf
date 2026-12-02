# MMADF V4.2 — Warm-policy selection and calibration audit

## Research status

V4.2 is an exploratory **shadow** evaluation. It does not promote a detector, overwrite operational V2 scores, mutate `declarations`, or create database model artifacts. Its source data are the previously inspected synthetic declarations; results are not prospective independent validation.

## Frozen modelling architecture

Reuse the exact V4 training pipeline, seed **42**, 70% training / 15% calibration / 15% held-out declarants, 200-tree Isolation Forest and true trained PyTorch LSTM. **Risk-category features are neutralized** before training because their submission-time snapshots cannot be verified. The warm IF and LSTM scores are obtained from a single fit; no retraining or tuning is permitted based on held-out outcomes. Cold-start uses the unchanged V4 cold IF decisions in each policy for a paired whole-system comparison.

The frozen candidates are **LSTM-only warm**, **IF+LSTM warm** (pre-existing 25% IF / 75% LSTM weight), and **Hybrid-L1 / LSTM-L2**. Mixed decisions require both the hybrid Level 1 positive decision and the LSTM-only Level 2 positive decision; this maintains the security invariant *Level 2 implies Level 1*, but can reduce Level 2 recall.

## Calibration

Separate L1 and L2 thresholds are built from **normal-only warm calibration declarants** (not test labels) with two predeclared methods:

- Normal-row score quantiles: q90 for L1, q95 for L2.
- Declarant-cluster bootstrap upper-FPR heuristic with 200 resamples from V3.3. Upper bootstrap FPR is estimated on the calibration cohort; this does **not** guarantee a held-out or prospective FPR bound.

Run all policies and both threshold methods on identical held-out warm transactions. Report TP/FP/TN/FN, precision, recall, F1, false-positive rate, alert count and alerts per 100. Also report cold and whole-system results without changing cold thresholds. Do not use test outcomes to select a deployment policy.

## Distribution shift and study limits

Calibration CSV records median, 95th and 99th score quantiles on calibration and held-out warm groups, along with test-normal FPR. A large score tail may indicate cohort shift, rare atypical declarants or reconstruction-error instability. It is not evidence on its own of a specific fault, and thresholds cannot be repaired legitimately by retuning them to the test cohort.

The same 10k synthetic declarations have been studied repeatedly. Even after disjoint declarant splits, this is **not external validation**. Comparing arms on these held-out records is descriptive. Promotion must await independent prospective/externally sourced data, point-in-time feature provenance, documented investigation capacity and error-cost assumptions, and clustered uncertainty intervals.

## Running

Open Streamlit **Detection → V4.2 Neutralized Warm-Policy Selection & Calibration** and run the shadow study. Export `mmadf_v42_policy_metrics.csv` and `mmadf_v42_calibration_diagnostics.csv`. Automated tests can be run with `python -m unittest discover -s tests -p 'test_*.py' -v`; no operational database write is included.

### CI verification gate

Do not merge V4.2 or represent its shadow study as operational until the full offline regression workflow reports success. Repository UI visibility and CI status are distinct from scientific held-out performance.\n