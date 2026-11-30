# MMADF V3.3 — group-aware calibration and robustness

**Status:** non-destructive, exploratory research comparison. The active V2 scoring logic and historical alerts are unchanged.

## Background

V3.2 held-out-declarant experiments achieved mean false-positive rates near—but not consistently under—the requested Level 1 10% and Level 2 5% limits. This study does not modify features or change the underlying trained Isolation Forest. It tests whether *threshold calibration* is more robust when correlated examples belonging to the same declarant are treated as a group.

## Predeclared method

Use fixed repeated random seeds 11, 23, 42, 57, 101 and split **declarant IDs** into train/calibration/test groups at 70% / 15% / 15%. Test only each declarant's first four declarations; train the V3.2 isolated-commodity seven-feature Isolation Forest only on confirmed normal cold-start examples from training declarants. No labels from held-out declarants influence fitting or threshold selection.

Evaluate two policies with the **identical raw anomaly scores and test transactions**:

- **V3.2 row-percentile:** normal-only calibration score percentile at 0.90 for L1 and 0.95 for L2; flag when score strictly exceeds threshold.
- **V3.3 declarant-aware calibration:** candidate cutoff quantiles fixed at 0.90, 0.91, ..., 1.00. At each threshold, bootstrap entire *calibration declarants* (400 replicates) rather than transaction rows, calculate the empirical calibration false-positive fraction for each replicate, and select the lowest candidate threshold whose **90th percentile of bootstrap calibration FPR** does not exceed 10% at L1 or 5% at L2.

The bootstrap criterion is a *heuristic conservative calibration policy*, **not** a finite-sample coverage guarantee and not an assumption of independent transactions. It may select a very high threshold, including the maximum calibration score (zero calibration alerts). No thresholds or model weights are chosen by inspecting test outcomes.

Report per-seed TP, FP, TN, FN, recall, precision, F1, FPR and calibration FPR. Compute paired test-group bootstrap deltas (V3.3 minus V3.2) with declarant clusters; do not pool the overlapping seeds as independent replications or claim statistical significance. A lower test FPR that also destroys recall is not a useful win.

## Reproduction

In the dashboard, select **Detection → Run V3.3 Calibration & Robustness Study**. Download the CSV; both data and model evaluation are in-memory and read-only. For CI run `python -m unittest discover -s tests -p 'test_*.py' -v`.

## Limits and promotion

All the original records come from an already examined synthetic customs dataset. The five repeated group splits overlap. The V3.2 isolated commodity reference is restricted to causally prior training declarants, but the result remains an exploratory retrospective study. The operational MMADF V2 model, its scores, alerts and database artifact remain unchanged.

Promoting an upgraded cold-start model still requires a separately sourced independent dataset plus a complete live-app smoke test, measurable recall at acceptable false-positive rate, and operator review.
