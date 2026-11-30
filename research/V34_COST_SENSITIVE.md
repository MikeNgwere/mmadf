# MMADF V3.4 — Cost-sensitive cold-start threshold study

**Status:** read-only and exploratory, not a promoted fraud detector. V2 remains operational. No production anomaly scores, fraud alerts, transaction statuses or model artifacts are changed by this research study.

## Question and motivation

V3.3 reduced cold-start false positives at the expense of fraud recall. V3.4 tests whether different assumptions about the relative operational consequences of a missed fraud versus a false investigation could justify different **thresholds for the same trained model**. The fixed scenarios are **FN:FP = 5:1, 10:1, 20:1, 50:1**. These are *hypothetical dimensionless costs*, not known USD revenue losses. Actual customs enforcement costs, recovered duties, legal fairness and investigation capacity have not been measured.

## Experimental design

Use five predefined seeds **11, 23, 42, 57, 101**, 70%/15%/15% split by declarant ID, the **first four declarations of each declarant**, the original seven causal features with training-only commodity baselines, and the same cold-trained 200-tree Isolation Forest in every policy. Only confirmed legitimate cold-start training records are used to fit the detector and scaler. The test declarants and their labels never participate in model training or calibration.

Compare three policies on **identical scored test records**:

- **V3.2 percentile:** choose 90th/95th percentile of normal calibration scores for Level 1/Level 2. Strict `>` triggers alert.
- **V3.3 bootstrap:** threshold chosen to satisfy an approximate declarant-cluster bootstrap upper calibration FPR criterion. Reproduces the existing conservative V3.3 policy.
- **V3.4 cost-sensitive:** select among fixed 50th–100th percentile cutoffs of **normal calibration scores**. For each level, minimise `FP + r × FN` using labelled **calibration** declarations, subject to an empirical calibration FPR cap **L1 <=10%, L2 <=5%**. Calibration fraud labels are used for cost tuning, never labels from test declarants. This makes V3.4 a supervised threshold-selection study, not a purely unsupervised detector.

Level 2 is forced to have a threshold **at least as high as Level 1** for the same policy. For the test group calculate confusion matrix counts, precision, recall, F1, FPR, review volume per 100 records, and the hypothetical cost per 100, using `(FP + r × FN) × 100 / n_test`. Compare results at the same hypothetical cost ratio, not at a different ratio or on a different split.

## Interpretation and research limits

All five splits reuse the previously inspected synthetic dataset, are **not independent trials**, and cannot establish prospective detection accuracy or guaranteed FPR control. Low false-positive rates at the cost of missing most fraud may be unacceptable even if an arbitrary cost function indicates savings. The selected model and loss ratio are not financially validated; report sensitivity across all four ratios rather than one 'best' number. A cost-sensitive threshold tuned to fraudulent calibration labels must not be described as entirely unsupervised.

The current dashboard adds an optional **Detection → Run V3.4 Cost-Sensitivity Study** control and downloadable full CSVs. No automatic deployment or model promotion is allowed. A future production decision requires independent, previously unseen data, documented investigation costs, fairness and resource constraints, and review by domain experts.

## Verification

Run `python -m unittest discover -s tests -p 'test_*.py' -v`. This checks no production credentials or database writes. The real Streamlit study performs only read-only source queries and all modelling in memory.
