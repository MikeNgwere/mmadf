# MMADF V3.2 — Dedicated cold-start IF and group-isolated references

**Scope:** research candidate only. No training artifacts, historical anomaly scores, fraud alerts, declarant statuses or production model configuration are changed by the V3.2 study. The existing V2 IF–LSTM path continues to score operational records.

## Motivation

The V3.1 five-seed results showed a substantial average cold-start improvement when IF was trained on first-four transaction history instead of established-declarant history. At Level 1, mean F1 rose from 0.09287 to 0.20019; at Level 2 from 0.08300 to 0.20794. These results are exploratory on synthetic data.

## V3.2 design

V3.2 is a candidate two-regime architecture:

1. **Cold start (first four transactions per declarant):** dedicated Isolation Forest, trained on normal early-declarant transactions, with normal-only calibration thresholds.
2. **Warm start (fifth and later):** retain the existing genuine LSTM hybrid, separately calibrated and versioned. V3.2 does not retrain or promote that operational warm branch.

The seven original causal features remain unchanged for the dedicated cold model. The V3.2 ablation corrects an important baseline leakage caveat: commodity medians for the value-deviation feature are built from **chronologically earlier training-group declarants only**, so transactions belonging to calibration/test groups do not contribute to this shared reference. Every fold trains the corrected reference independently.

## Predefined validation

The same fixed seeds as V3.1 are used: 11, 23, 42, 57, 101. Each experiment splits declarants into training (70%), calibration (15%), and evaluation (15%) groups. All arms use normal-only IF training, the same 200-tree IF settings, and strict > 90th/95th percentile thresholds from normal-only calibration declarants. The first four transactions of the evaluation declarants are labelled *cold*. A held-out fraud label is never used to fit/scale a model or select thresholds.

Compare three arms on exactly the same evaluation transactions:

- V3.1 warm-fit original seven features
- V3.1 cold-fit original seven features
- V3.2 cold-fit original seven features with group-isolated commodity baselines

For each seed and level, report TP/FP/TN/FN, precision, recall, F1, and FPR, plus paired differences and 400 resamples of **declarant-cluster** bootstrap intervals.

**Caveat:** This is still retrospective exploratory synthetic-data analysis. The repeated folds overlap and share the same data-generating process; confidence intervals per split do not confer independent prospective validation. V3.2 has no independently validated live performance yet.

## Reproduction

Run `python -m unittest discover -s tests -p 'test_*.py' -v` in a configured Python environment. In the existing dashboard select **Detection → Run V3.2 Cold-Start Comparison**. Download the CSV of per-seed metrics and inspect the paired delta columns. No result should be used to claim superiority solely from a higher mean F1 on already-inspected data.

## Promotion criteria

The frozen V2 operational model remains in use. Before promotion, require successful application integration checks, a new untouched validation cohort of declarants, robust cold-start FPR near stated budgets, and acceptable recall relative to the existing cold baseline. No automatic update to operational alerts or scores occurs.
