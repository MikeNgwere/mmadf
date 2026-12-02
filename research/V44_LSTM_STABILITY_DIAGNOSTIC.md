# MMADF V4.4 — LSTM Stability and Normalization Diagnosis

**Research-only shadow diagnostic**. No new detector, no tuned deployed threshold, no updates to Supabase operational scores, model artifacts, live alerts or operational V2. V4.4 reuses the frozen V4 trained LSTM state, warm IF scaler, all-normal training windows, risk-feature-neutralized transform and declarant-disjoint calibration/test groups. Run seed 11, 23, 42, 57 or 101 individually.

## Motivating anomaly

V4.3 reported unusually wide LSTM normalized score tails. In `src/live_scoring_v3.py`, normalized temporal score is `(raw reconstruction MSE - normal_training_p50) / max(normal_training_p95 - normal_training_p50, 1e-9)`. Therefore extreme normalized values might reflect substantial raw reconstruction MSE, unusual input scaling, a small training-error normalization denominator, or some combination. Observed quantile mismatches **cannot** identify a cause without additional diagnostics.

## V4.4 evidence checks

1. Replay **the same** LSTM weights and warm IF feature scaler returned from `train_integrated`. Compute raw MSE with `_lstm_errors`; verify its normalized reconstruction matches previously returned warm LSTM score for train, calibration and held-out cohorts.
2. Report train/calibration/test raw MSE and normalized-score median, P95, P99 and max, normalizer denominator and whether the 1e-9 denominator floor activates. Report fraction above **training** raw-error P99 (a descriptive reference, not a new threshold).
3. Compare absolute standardized feature-value P95/P99 in warm windows across cohorts, and calculate aggregated, feature-wise reconstruction MSE for the 20 highest-error warm test windows. Only aggregate values are reported; transaction/declarant identifiers and row-level sensitive feature values are not exported. Top observations are diagnostic descriptions, not used for model selection or threshold fitting.
4. Report cold IF percentile versus existing cluster-bootstrap threshold calibration as an unchanged reference. The cold calibration is **not** retuned on held-out labels.

## Scientific safeguards

Training, normal calibration and test declarants are disjoint within each run; across seed runs they overlap. Two current mutable risk features are neutralized. No labels from test records participate in model fitting, normalization or threshold selection; test fraud labels only describe retrospective diagnostic cohorts and FPR/recall. All candidates are from repeatedly inspected synthetic records; this is not independent prospective validation. Even a denominator floor being inactive does not disprove normalization amplification.

## Dashboard

Detection → **V4.4 LSTM Reconstruction Error & Normalization Diagnostic** (directly below V4.3), run a seed separately, repeat for remaining four. Exports: `mmadf_v44_lstm_score_audit.csv`, `mmadf_v44_feature_attribution.csv`, and `mmadf_v44_cold_calibration.csv`. Accumulated reports live only in Streamlit session memory; download before refreshing or rebooting.

## Research decision gate

Only after the diagnostic results identify which component drives extreme scores should the study design consider predeclared prospective transforms or model regularization. Do not promote V4.4 into production; retain V2 as-is and obtain external, point-in-time feature evidence before future deployment decisions.
