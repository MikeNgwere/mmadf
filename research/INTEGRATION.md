# MMADF publication integration

The corrected research implementation is separate from the legacy deployed prototype. Do not deploy or overwrite historical scores until staging parity is verified.

## Scoring contract
Seven features in order: value_deviation_ratio, hs_risk_category, declarant_risk_tier, submission_hour, freq_30d, freq_7d, days_since_last. StandardScaler fitted on normal training rows. IF raw score = negative score_samples. LSTM encoder and decoder each have 16 hidden units; decoder receives repeated final encoder hidden state. Reconstruction MSE over sequence and features. Normalize each score by subtracting its normal-training median and dividing by max(Q95-Q50, 1e-9). Scores are unbounded, not probabilities. Fuse with calibration-selected IF weight; fall back to IF when temporal history is unavailable. Alert level 2 if score > tau2, otherwise level 1 if score > tau1, otherwise 0. Thresholds are calibrated separately on legitimate calibration rows with quantile method higher, at 5% and 10% FPR targets respectively.

## Legacy incompatibilities verified in src/ensemble.py
- SQL sets both frequency features to 1 and filters unscored rows before computing LAG.
- Temporal score cached per declarant, rather than per transaction.
- Fusion fixed at 0.5 and rejects negative temporal scores, which are valid under corrected normalization.
- Fixed legacy thresholds and >= comparison do not match research calibration.
- Existing fpr_est is an alert rate, not a labelled false positive rate.
- Existing evaluate_full uses ensemble threshold as a rule baseline and does not isolate a held-out set.
- SHAP describes IF only, not the full hybrid.

## Release gates
Persist scaler, IF model, LSTM state, sequence length, normalization quantiles, weight, thresholds, training cutoff, feature contract and model version together. Reconstruct causal histories before selecting unscored rows. Verify historical risk-tier availability. Test offline scoring parity and boundary/fallback cases, then test database writes in an isolated staging database. Check database and UI support for unbounded scores. Preserve old scores and alerts; do not mix model versions. No production deployment or end-to-end verification is claimed.
