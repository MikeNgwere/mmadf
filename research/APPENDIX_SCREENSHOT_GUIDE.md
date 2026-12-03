# MMADF paper appendix screenshot workflow

## Objective

This read-only **Paper Appendix** Streamlit page corresponds to Appendix C of the final ZCICT paper, *AI-Driven Database Anomaly Detection for Fraud Prevention*. It does not modify the operational V2 model or retrospectively promote the V4.3 research candidate.

From the application's horizontal navigation select **📸 Paper Appendix**, then use the figure selector:

- **C1** Versioned V2 score totals and chart by declaration submission date (not a measured wall-clock real-time latency claim).
- **C2** Actual stored V2 Level 1 review-queue entries.
- **C3** Actual stored V2 Level 2 priority-queue entries. Alerts remain recommendations for human investigation.
- **C4** Selected alert's stored feature profile, **not SHAP** unless a genuine attribution artifact is independently present and verified. This page deliberately does *not* call raw feature magnitudes SHAP.
- **C5** Distribution of the seven stored V2 features among unflagged, L1 and L2 records, **not a true-label normal-versus-fraud experiment**.

Take screenshots with the figure heading and source caption in frame. Use the actual row counts and chart titles displayed; if no data are present, do not invent rows or results to fill the view.

## Manuscript alignment notes

Final Appendix C C3/C4 captions refer to SHAP explanations. The operational `anomaly_scores.feature_vector` contains feature input values and is **not** attribution evidence. Before using a C4 screenshot, change the manuscript caption to "Per-alert stored feature profile (not SHAP attribution)" or provide a verified feature attribution mechanism and record its provenance. Do not claim SHAP JSONB attribution merely from a populated feature_vector field.

Final Appendix C C5 currently describes anomalous-versus-normal transaction patterns; this dashboard groups by **operational alerts**, not confirmed fraud labels. Caption correctly as "Feature distribution among unflagged, Level 1 and Level 2 operational V2 records."

The research V4.3 five-seed metrics in Tables II and III are separate from these operational screenshots; do not label these screens V4.3 validation.

## Safety

Queries only issue SELECTs. There are no buttons to modify alerts or run detection cycles on this page. Existing administrative pages remain unchanged. Avoid showing real identities when presenting screenshots publicly unless the synthetic/de-identified source is verified. You can crop a screenshot to omit declaration IDs if required.
