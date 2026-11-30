# MMADF V3 shadow validation: cold-start versus warm-start

**Status:** research candidate. The live operational model remains **MMADF V2** until an explicit future promotion. This branch adds an on-demand shadow comparison to the existing **Detection** page.

## Why this is necessary

An inspection of 600 V2-scored declarations found only **5** with a valid 5-transaction temporal window. The other **595** used Isolation Forest as a fallback but were compared against a **hybrid-calibrated** threshold. That mixed two score distributions and contributed to excessive false alerts.

## Mathematical correction

Let (s_{IF}) be the training-normalised IF anomaly score and (s_{LSTM}) the training-normalised LSTM reconstruction error. The original feature definitions and five-step temporal architecture are retained.

- **Cold start (less than five declarations for the same declarant):** (s = s_{IF}). Set L1/L2 thresholds at the 90th/95th percentiles of **reserved legitimate cold-start reference scores**.
- **Warm start (at least five declarations):** (s = \alpha s_{IF}+(1-\alpha)s_{LSTM}). Select (alpha) on a chronological calibration period, then set L1/L2 thresholds at the 90th/95th percentiles of **legitimate warm-start hybrid scores**.
- Both routes use strictly greater-than ((>)) comparisons. Level 2 is nested inside Level 1.

Cold reference examples are removed from both IF fitting and the LSTM's fitting windows, so training does not directly reuse those threshold-calibration examples. The V3 model is frozen and versioned separately in `mmadf_model_artifacts`.

## Evaluation and limitations

The existing dataset contains **10,003 declarations**, of which **9,200** are labelled normal, **800** fraud and **3** unlabelled (at database inspection).

Under chronological 60%/20%/20% partitions, an exploratory SQL check found approximately 1,999 cold rows in the first 60%, **one** in the middle 20%, and **zero** in the final 20% (using the true 5-step declarant-history condition).

Consequently the final chronological holdout **cannot independently validate the cold-start policy**. The V3 shadow UI replays the *frozen* V2 model and V3 on the final chronological partition, but these data have already been inspected when examining V2. Report the comparison as **exploratory**, not new confirmatory evidence of superior F1, calibration or statistical significance.

A further study should evaluate genuinely new or held-out declarants, with no transactions from those declarants used in fitting or threshold selection. Do not construct an artificially strong comparison by moving already-inspected records into a supposedly untouched test sample.

## Supplementary cold-start evaluation with unseen declarants

The shadow comparison additionally trains a **separate** Isolation Forest on 70% of declarants, selects cold-start thresholds using 15% **different** declarants, and evaluates the first four declarations of the remaining 15% **unseen** declarants. The split uses a documented fixed seed (42), and the model/threshold selection do not use labels from the evaluation declarants. This estimates cold-start performance across entity groups.

This supplementary model is *not* the operational V3 model; therefore, its precision, recall and FPR must not be cited as the operational V3 model's own results. The shared commodity-value baselines incorporate causally prior transactions from several groups, so this is an exploratory entity-disjoint test rather than a fully independent prospective deployment.

## Reproducing the shadow run

1. Check out this branch and install the existing pinned CPU PyTorch environment.
2. Run `python -m unittest discover -s tests -p 'test_*.py' -v`.
3. Deploy the branch's additive **Detection → Train & Compare V3 (shadow only)** panel.
4. Select the button. The workflow fits a separate V3 artifact if needed, loads the frozen V2 artifact, then scores and compares the models in memory.
5. Inspect Level 1/Level 2 TP, FP, TN, FN, F1, recall and FPR per regime and the exploratory paired exact McNemar comparison.

**No data in `declarations`, `anomaly_scores`, `alerts` or historical score tables is updated by the V3 shadow function.** Only a new model artifact row may be created.

## Promotion gate

Do not replace V2 until V3 produces valid results on unseen-declarant data and passes an end-to-end Streamlit + Supabase smoke test. A lower false-positive rate on the old V2 holdout is insufficient grounds for promotion.
