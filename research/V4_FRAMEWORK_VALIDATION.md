# MMADF V4 — Integrated Shadow IF/LSTM and Validation Protocol

## Scope

V4 is **a combined two-regime experimental model**, not a production-model replacement. It does not modify existing V2 scoring or historical alerts. Its experiment runs entirely in memory, reading declarations from the existing Supabase dataset.

V3.1–V3.4 compared cold-start IF configurations on already-inspected synthetic records. These experiments were useful for research development but do not demonstrate external or prospective generalisation. V4 combines the best-supported architecture and separately reports performance by regime rather than promising superior accuracy.

## Integrated architecture

1. Sort transactions chronologically by submission time and declaration ID, then derive causal seven-dimensional features. Commodity baselines can include only *chronologically prior training-declarant transactions*, avoiding evaluation/calibration entities contributing cross-declarant commodity value references.
2. Split **declarants**, not rows, 70% training, 15% calibration, 15% evaluation with fixed seed 42. No IDs overlap.
3. **Cold model:** first four transactions of each declarant; 200-tree Isolation Forest fitted only on confirmed nonfraudulent cold transactions of training declarants, standardised separately.
4. **Warm model:** fifth and later transactions, with valid five-transaction sequences; separate 200-tree Isolation Forest and real PyTorch sequence reconstruction autoencoder with 16-unit encoder/decoder LSTMs. Only windows containing *entirely training-declarant, confirmed nonfraudulent* transactions fit the autoencoder; the anomaly model sees no evaluation fraud labels.
5. **Hybrid:** predefined IF weight 0.25 and LSTM-reconstruction-error weight 0.75 from the previously explored V3 experiment; weight is **not selected using V4 evaluation labels**. Its quality should be independently reassessed on new data. Both normalisers use training reference distributions only.
6. **Calibration:** standard strict `score > threshold`, independently for cold IF and warm hybrid using **normal-only calibration declarants**; Level 1 90th and Level 2 95th score quantiles. These reference alert budgets are **not** promised on future unseen entities.
7. **Evaluation:** holdout declarants include both early (cold) and later (warm) transactions; report TP/FP/TN/FN, F1, precision, recall and FPR for each regime and overall at both alert levels. A valid Level 2 alert always implies Level 1.

## No independent external test available

This integration **does not constitute the requested independent dataset validation**: the available 10,003-ish synthetic declarations and their potential fraud labels were inspected during V2–V3.4 experiments. The V4 group-held-out result is exploratory, despite disjoint declarant IDs within a split. No performance claim beyond this dataset can be made.

### Independent prospective study to complete V4 validation

Collect a distinct later-period or otherwise independent source dataset with sufficient new cold and established declarants, complete timestamped declaration histories, documented outcomes confirmed after investigations, and representative legitimate/fraud prevalence. Freeze model versions, weighting and thresholds before looking at independent labels. Avoid applying current per-declarant risk tiers that could have been revised using *future* investigation outcomes. When feasible, verify original risk-tier effective dates. Calculate per-regime and combined confusion matrices, calibration/drift, precision/recall/FPR, uncertainty intervals clustered by declarant, and operational investigation volume/cost assumptions. Decide model promotion only after independently confirming appropriate performance and obtaining authorisation.

## Reproducibility and deployment

- Run `python -m unittest discover -s tests -p 'test_*.py' -v` with pinned versions.
- Streamlit **Detection → Run V4 Integrated Shadow Validation** exposes the retrospective exploratory metrics and downloadable CSVs; no writes to `declarations`, `anomaly_scores`, `alerts`, or `mmadf_model_artifacts`.
- Operational V2 remains the existing deployed model until a separately reviewed, audited promotion. Do not misdescribe V4 as independently validated or production-certified.
