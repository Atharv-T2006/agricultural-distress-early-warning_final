"""Agricultural Distress Early Warning - Streamlit app."""
import warnings

import pandas as pd
import streamlit as st

from model_loader import DATA_DIR, feature_names, load_metadata, load_model, score

warnings.filterwarnings("ignore", message="X does not have valid feature names")

st.set_page_config(page_title="Agricultural Distress Early Warning", layout="wide")


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def read_csv(name):
    return pd.read_csv(DATA_DIR / name)


meta = load_metadata()
features = feature_names()
tm = meta["test_metrics"]

st.title("Agricultural Distress Early Warning")
st.caption(
    f"Model: {meta['model']} with {meta['imputation'].upper()} imputation, "
    f"stage: {meta['selected_stage']}. Target: {meta['target_definition']}."
)

with st.sidebar:
    st.header("Alert threshold")
    threshold = st.slider(
        "Probability at or above this is 'High'",
        0.05, 0.95, float(round(meta["alert_threshold"], 3)), 0.005,
        help="Default is the threshold chosen on validation data for a 20% alert budget.",
    )
    st.caption("Medium risk starts at half of the threshold.")
    st.header("Test-set performance")
    st.metric("PR-AUC", f"{tm['PR_AUC']:.3f}")
    st.metric("ROC-AUC", f"{tm['ROC_AUC']:.3f}")
    st.metric("Recall", f"{tm['Recall']:.2f}")
    st.metric("Precision", f"{tm['Precision']:.2f}")
    st.metric("Lift", f"{tm['Lift']:.2f}x")
    st.caption(
        "Distress is rare, so most alerts are false alarms. "
        "Use the score to prioritise districts, not to make final decisions."
    )

tab_score, tab_saved = st.tabs(["Score new data", "Saved results"])

with tab_score:
    st.subheader("Score districts with the registered model")
    st.write(
        f"Upload a CSV with the {len(features)} model feature columns "
        "(last year's crop, fertiliser, irrigation and weather values, all ending in `__lag1` "
        "or similar). Extra columns such as district name or year are kept in the output."
    )
    c1, c2 = st.columns(2)
    sample = (DATA_DIR / "sample_input.csv").read_bytes()
    c1.download_button("Download sample input CSV", sample, "sample_input.csv", "text/csv")
    uploaded = c2.file_uploader("Upload CSV", type="csv")
    use_sample = c2.checkbox("Use the sample rows instead", value=uploaded is None)

    df = None
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    elif use_sample:
        df = pd.read_csv(DATA_DIR / "sample_input.csv")

    if df is not None:
        missing = [c for c in features if c not in df.columns]
        if len(missing) == len(features):
            st.error("None of the model's feature columns were found. Check the column names.")
            st.stop()
        if missing:
            st.warning(
                f"{len(missing)} of {len(features)} feature columns are missing and will be "
                "filled by the model's imputer. Results are less reliable. "
                f"First missing: {', '.join(missing[:5])}"
            )
        with st.spinner("Scoring..."):
            scored = score(get_model(), df, threshold)

        counts = scored["risk_category"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows scored", len(scored))
        m2.metric("High risk", int(counts["High"]))
        m3.metric("Medium risk", int(counts["Medium"]))
        m4.metric("Low risk", int(counts["Low"]))

        id_cols = [c for c in scored.columns if c not in features and c not in
                   ("distress_probability", "alert", "risk_category")]
        show = scored[id_cols + ["distress_probability", "alert", "risk_category"]]
        st.dataframe(
            show.sort_values("distress_probability", ascending=False),
            width="stretch",
            column_config={"distress_probability": st.column_config.ProgressColumn(
                "distress_probability", min_value=0.0, max_value=1.0, format="%.3f")},
        )
        st.download_button("Download scored CSV", scored.to_csv(index=False).encode(),
                           "scored_districts.csv", "text/csv")

with tab_saved:
    st.subheader("Test-period results from the pipeline (2010 onward)")
    state = read_csv("agri_state_risk.csv")
    district = read_csv("agri_district_risk.csv")

    left, right = st.columns(2)
    with left:
        st.markdown("**Average distress probability by state**")
        st.bar_chart(state.set_index("State Name")["mean_probability"].sort_values(ascending=False))
    with right:
        st.markdown("**Alert rate by state (%)**")
        st.bar_chart(state.set_index("State Name")["alert_rate_pct"].sort_values(ascending=False))

    st.markdown("**Districts by risk**")
    states = ["All"] + sorted(district["State Name"].dropna().unique())
    pick = st.selectbox("State", states)
    d = district if pick == "All" else district[district["State Name"] == pick]
    st.dataframe(
        d.sort_values("mean_probability", ascending=False)[
            ["Dist Name", "State Name", "test_years", "actual_distress_years", "alert_years",
             "mean_probability", "alert_rate_pct", "district_risk_tier"]],
        width="stretch", hide_index=True,
    )

    st.markdown("**Model comparison across stages**")
    st.dataframe(read_csv("agri_stage_summary.csv"), width="stretch", hide_index=True)
