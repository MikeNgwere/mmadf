# MMADF V4.1 — Paired warm IF/LSTM ablation and feature-time audit

**Status:** shadow research validation and leakage assessment, not operational replacement. Existing V2 scoring, alerts, model artifacts, and user records are unchanged.

## Objective

V4 reported cold IF and warm IF+LSTM scores on *different transaction subsets*, so direct comparison did not establish whether the LSTM contributed predictive information. V4.1 compares three warm models **on exactly the same established-declarant records**:

- IF-only on warm training declarations (200-tree IF),
- genuine PyTorch LSTM-only trained on complete, normal-only five-transaction sequences,
- IF+LSTM weighted combination with frozen IF weight 0.25 and LSTM weight 0.75.

Each arm uses its **own 90th/95th percentile thresholds** from normal-only calibration declarants, giving nominal calibration alert budgets of 10%/5%. Report TP, FP, TN, FN, precision, recall, F1, FPR; compare the warm arm only to other warm arms, not to cold IF transactions.

## Strict split and limitations

Train, calibration, test declarants are disjoint using the established V4 fixed seed 42 and 70/15/15 group split. Fitting and normalisation use *training declarants only*. Threshold selection uses *calibration normals only*. Held-out fraud labels are used exclusively to report performance. There is no new independent dataset: all results are exploratory on the repeatedly examined synthetic dataset.

The existing V4 training method is reused unchanged apart from an optional **risk feature neutralisation** mode, which assigns fixed neutral constants to features 1 and 2 **before** IF scaling and LSTM training. This is a sensitivity study to identify whether historical availability uncertainty could matter. It does not retroactively demonstrate that any particular risk observation is incorrect or unavailable.

## Point-in-time leakage limitation (confirmed from database schema)

- `declarants.risk_tier`: current risk tier with **no historical effective dates**.
- `commodities.risk_category`: current HS category; `last_updated` exists, but **no sequence of effective-dated historical categories**.
- `declarations.submission_time`: historical declaration timestamp available.

The research app's current feature loader joins these current risk fields to historical transactions. Without historical snapshots, researchers cannot guarantee those risk values were known at each historical submission time. Neutralising these two fields and retraining provides a conservative check; the correct fix is to collect effective-dated, point-in-time risk records or replace them with independently verifiable contemporaneous attributes. **Do not assert that the existing risk data are leakage-free.**

## Calibration and drift diagnostics

Per-arm and tier, record normal calibration false-positive fraction, held-out test FPR, and median/90th percentile across declarant-specific normal alert fractions. Report calibration versus held-out score distribution quantiles. Differences point to distribution shift or imperfect calibration; the 10%/5% budgets are *reference targets*, not test guarantees.

## Independent validation and production gate

Independent validation remains incomplete. Obtain a separately sourced or later period never used to choose features, models, thresholds or LSTM weighting; freeze the pipeline; assess clusters and changing risk histories; validate recall, FPR, F1 and review capacity; review model governance/security before promoting. Shadow studies perform no operational DB writes.

## Reproduction

Run `python -m unittest discover -s tests -p 'test_*.py' -v` with pinned dependencies, or open **Detection → Run V4.1 Ablation & Leakage Audit** for CSV downloads of matched warm-model results, calibration distribution diagnostics and feature-time provenance warnings. The results are exploratory even if one arm improves F1.
