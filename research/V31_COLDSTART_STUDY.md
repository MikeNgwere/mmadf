# MMADF V3.1 — repeated cold-start validation

**Status:** exploratory read-only study. The live operational model remains V2; the original dashboard is unchanged apart from an optional research button in Detection.

## Motivation

The entity-disjoint cold-start experiment using 75 test declarants returned Level 1 F1 0.0923, recall 0.1111 and FPR 0.1282; at Level 2 it returned F1 0.1132, recall 0.1111 and FPR 0.0842. The model missed 24 of 27 known fraudulent cold-start records in that test. These are results from a separately trained Isolation Forest, not the deployed V3.

## Predefined V3.1 comparisons

Five deterministic seeds: 11, 23, 42, 57, 101. For each seed, split declarants 70% training, 15% calibration, 15% held-out testing. A cold-start record is one of a declarant's first four chronological declarations. Test fraud labels are used **only** for scoring classification outcomes. Each arm fits a separate Isolation Forest with 120 estimators, identical seed, normal-only training, and thresholds from **normal-only** calibration entities at the 90th and 95th percentiles:

| Arm | Fit population | Features |
| --- | --- | --- |
| old7_warm | legitimate established-declarant transactions in training groups | existing seven causal features |
| old7_cold | legitimate first-four transactions in training groups | existing seven causal features |
| safe10_cold | legitimate first-four transactions in training groups | ten current-transaction-only numeric features |

The ten current-only features are log declared value, log weight, log unit value, HS risk category, declarant risk tier, sin/cos hour, sin/cos weekday, and missing-weight flag. Country-of-origin and HS-code categorical identifiers are not used in this baseline. Weight zero or missing is handled without dividing by zero; only contemporaneously available data are used.

**No feature weights or score thresholds are optimised on test labels.** All three arms evaluate exactly the same unseen declarant IDs and cold-start transactions in each split. Output includes TP, FP, TN, FN, precision, recall, F1, FPR, and a 500-resample test-declarant cluster-bootstrap interval for each metric and split. Repeated splits overlap, so split metrics are **not independent samples**, and reported means are robustness summaries only.

The old-seven-feature comparator uses causally prior cross-entity commodity-value baselines. This is retained to match V3, but is not fully group-isolated and is an explicit limitation. The current-only safe-ten comparator avoids these cross-entity baselines.

## Reproduction

The CI workflow runs `python -m unittest discover -s tests -p 'test_*.py' -v`. In the public Streamlit dashboard, use **Detection → Run V3.1 Cold-Start Study**. It performs read-only DB fetches, fits models in memory and creates downloadable CSV tables. No rows in `declarations`, `anomaly_scores`, `alerts` or `mmadf_model_artifacts` are written by the study.

## Interpretation

The study identifies whether training on cold-only examples or choosing current-only cold-safe features improves robustness. It **does not establish generalisation to independent real customs data** or validate any empirical false-positive guarantee beyond sampled entities. Continue using V2 operational scoring. Only consider promoting V3.1 after independent prospective/group-disjoint evaluation and a complete live smoke test.
