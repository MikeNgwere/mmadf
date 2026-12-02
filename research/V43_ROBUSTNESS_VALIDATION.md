# MMADF V4.3 — Cold/Warm Robustness and Tail Audit

**Status:** Exploratory research shadow study. Not a new operational model.

## Objectives and design

V4.2 improved held-out overall false-positive rates after conservative calibration but cold IF and warm LSTM calibration remain uncertain. V4.3 tests frozen percentile and declarant-bootstrap thresholds on **both** regimes, repeating the standard group-disjoint 70/15/15 split with seeds **11, 23, 42, 57, 101**. Seeds reuse the same previously investigated synthetic records and overlap across evaluations: averages do not establish independent validation or a new confirmatory trial.

The feature mode remains **neutralized** for both currently unsnapshotted risk features. Each seed fits dedicated cold IF and genuine five-step PyTorch warm LSTM in memory, using only normal training group rows; thresholds use normal-only calibration declarants. The study uses cold IF and warm LSTM only, as predefined comparisons—no search for a best ensemble on test labels. Strict thresholds use row 90th/95th percentiles or the existing V3.3 90%-upper clustered FPR heuristic. No cost or threshold tuning based on test-group fraud outcomes.

## Measurements

- Cold and warm TP/FP/TN/FN, precision, recall, F1, FPR and comparison with nominal L1 10% / L2 5% targets;
- Normal-calibration versus test-normal, test-fraud and all-test 50th/95th/99th score quantiles to **describe**, not diagnose conclusively, LSTM tails;
- Within-seed cluster-resampled paired confidence intervals for bootstrap-minus-percentile differences; the test declarant, not transaction row, is the resampling unit.
- Descriptive mean/min/max F1 and FPR across overlapping seeds, with counts of seeds above budget.

**Interpretive cautions:** Bootstrap upper calibration FPR is not a held-out guarantee. A large score-tail difference does not, by itself, prove leakage, overfitting or covariate shift; additional prospective source investigation is required. Even five repeated splits on the same synthetic population cannot constitute external validation.

## Dashboard workflow

Open **Detection → V4.3 Robustness, Cold Calibration & LSTM Tail Audit**. Select one predeclared seed and click **Run V4.3 Selected Split**. Run each remaining seed separately; reports accumulate in the Streamlit session without retraining multiple models per click. Save each CSV before refreshing or restarting, since session state is transient. Export (1) `mmadf_v43_regime_calibration.csv`, (2) `mmadf_v43_score_tails.csv`, (3) `mmadf_v43_paired_intervals.csv`.

## Gate for further development

Do not recommend changing operational V2. Confirm a stable cold FPR policy across predeclared splits, document test-normal vs calibration score tails and uncertainty, then obtain independent real-world temporal/effective-dated sources before promotion. This study does not write model artifacts, scores or alerts.
