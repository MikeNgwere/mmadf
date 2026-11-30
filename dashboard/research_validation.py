"""Read-only, versioned MMADF research results from Supabase PostgreSQL.

This page deliberately does not train models, edit production anomaly scores,
or conflate archived experiment metrics with live alert records.
"""
import io
import pandas as pd
import plotly.express as px
import streamlit as st


def render_research_validation(query):
    st.header("🧪 Verified Research — MMADF V2")
    st.caption(
        "Independent research experiment summaries imported from reproducible "
        "offline evaluations. These are NOT live production detections. "
        "Original operational anomaly scores and alerts remain separate."
    )
    runs = query("""
        SELECT run_id, model_version, experiment_type, source,
               dataset_description, validation_strategy, created_at, metadata
        FROM public.mmadf_research_runs
        ORDER BY created_at DESC
        LIMIT 30
    """)
    if runs.empty:
        st.warning("No verified research runs are available to display.")
        return
    selected = st.selectbox("Verified experimental run", runs["run_id"].tolist())
    r = runs.loc[runs["run_id"] == selected].iloc[0]
    st.markdown(f"**Model version:** `{r['model_version']}`  |  "
                f"**Experiment:** {r['experiment_type']}")
    st.caption(str(r["validation_strategy"]))
    st.info("This tab uses versioned experiment summaries. "
            "It does not claim that an experiment has been rerun on the deployed server.")

    metrics = query("""
        SELECT fold, model, alert_level, tp, fp, tn, fn,
               precision, recall, f1, fpr
        FROM public.mmadf_research_metrics
        WHERE run_id=%s
        ORDER BY alert_level, fold, model
    """, (selected,))
    if metrics.empty:
        st.info("This run contains statistical-test evidence; fold-level metrics have not yet been imported.")
    else:
        for c in ["tp", "fp", "tn", "fn", "alert_level", "fold"]:
            metrics[c] = pd.to_numeric(metrics[c], errors="coerce")
        for c in ["precision", "recall", "f1", "fpr"]:
            metrics[c] = pd.to_numeric(metrics[c], errors="coerce")
        summary = metrics.groupby(["model", "alert_level"], as_index=False)[
            ["tp", "fp", "tn", "fn"]].sum()
        summary["precision"] = summary["tp"] / (summary["tp"] + summary["fp"]).replace(0, float("nan"))
        summary["recall"] = summary["tp"] / (summary["tp"] + summary["fn"]).replace(0, float("nan"))
        summary["f1"] = (2 * summary["tp"] /
                         (2 * summary["tp"] + summary["fp"] + summary["fn"]).replace(0, float("nan")))
        summary["fpr"] = summary["fp"] / (summary["fp"] + summary["tn"]).replace(0, float("nan"))
        summary["evaluated"] = summary[["tp", "fp", "tn", "fn"]].sum(axis=1)
        summary["alert_level"] = summary["alert_level"].map({0: "Standalone", 1: "Level 1", 2: "Level 2"}).fillna("Other")

        st.subheader("Evaluated classification outcomes")
        for _, s in summary.iterrows():
            st.markdown(f"**{s['model']} — {s['alert_level']}**")
            cols = st.columns(5)
            cols[0].metric("Transactions", f"{int(s['evaluated']):,}")
            cols[1].metric("True positives", f"{int(s['tp']):,}")
            cols[2].metric("False positives", f"{int(s['fp']):,}")
            cols[3].metric("F1 (pooled)", f"{s['f1']:.4f}")
            cols[4].metric("FPR (pooled)", f"{s['fpr']:.2%}")
        st.caption("Pooled F1 is calculated from summed TP/FP/FN; it can differ "
                   "from the average of fold-level F1 scores.")
        st.dataframe(summary, use_container_width=True, hide_index=True)
        plot_data = summary.melt(
            id_vars=["model", "alert_level"],
            value_vars=["precision", "recall", "f1", "fpr"],
            var_name="metric", value_name="value"
        )
        fig = px.bar(plot_data, x="metric", y="value", color="alert_level",
                     barmode="group", title="Pooled classification metrics")
        fig.update_layout(yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
        st.subheader("Per-fold confusion matrix counts and metrics")
        st.dataframe(metrics, use_container_width=True, hide_index=True)
        st.download_button(
            "Download validated fold metrics (CSV)",
            data=metrics.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected}_fold_metrics.csv", mime="text/csv",
        )

    tests = query("""
        SELECT test_name, model_a, model_b, statistic,
               p_value, adjusted_p_value, details
        FROM public.mmadf_research_tests
        WHERE run_id=%s
        ORDER BY test_name, model_a, model_b
    """, (selected,))
    st.subheader("Statistical significance and reproducibility")
    if tests.empty:
        st.warning(
            "Paired statistical-test records for this run have not yet been "
            "imported. No p-value or significance conclusion is displayed."
        )
    else:
        st.dataframe(tests, use_container_width=True, hide_index=True)
        st.download_button(
            "Download statistical tests (CSV)",
            data=tests.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected}_tests.csv", mime="text/csv",
        )
    predictions = query("""
        SELECT COUNT(*)::integer AS n
        FROM public.mmadf_research_predictions
        WHERE run_id=%s
    """, (selected,))
    n = int(predictions.iloc[0]["n"]) if not predictions.empty else 0
    st.caption(f"Stored transaction-level research predictions: {n:,}. "
               "No live model execution is performed by this read-only page.")
