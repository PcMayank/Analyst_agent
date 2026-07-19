import streamlit as st
import pandas as pd
from agent.profiler import profile_data
from agent.cleaner import get_cleaning_plan, execute_cleaning_plan
from agent.model_selector import train_and_compare_models
from agent.explainer import generate_report
from agent.critic import self_critique

st.set_page_config(page_title="Autonomous Data Analyst Agent", layout="wide")
st.title("🤖 Autonomous Data Analyst Agent")
st.caption("Upload a raw CSV — the agent profiles, cleans, models, and explains it end-to-end.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("Raw Data Preview")
    st.dataframe(df.head())

    target_col = st.selectbox("Select the target column to predict", df.columns)

    if st.button("Run Agent"):
        with st.spinner("Step 1/5: Profiling data..."):
            profile = profile_data(df)
        st.subheader("📊 Data Quality Summary")
        st.write(profile["llm_summary"])

        with st.spinner("Step 2/5: Deciding cleaning strategy..."):
            plan = get_cleaning_plan(profile)
        st.subheader("🧹 Cleaning Plan")
        st.json(plan)

        with st.spinner("Step 3/5: Cleaning data..."):
            cleaned_df = execute_cleaning_plan(df, plan)
        st.write(f"Cleaned shape: {cleaned_df.shape}")

        with st.spinner("Step 4/5: Training and comparing models..."):
            model_results = train_and_compare_models(cleaned_df, target_col)
        st.subheader("🏆 Model Comparison")
        st.json(model_results["results"])
        st.write(f"**Best model:** {model_results['best_model_name']}")
        if model_results["feature_importance"]:
            st.subheader("🔑 Top Feature Importances")
            st.bar_chart(model_results["feature_importance"])

        with st.spinner("Step 5/5: Running self-critique + generating report..."):
            critique = self_critique(cleaned_df, target_col, model_results)
            report = generate_report(profile, plan, model_results)

        st.subheader("⚠️ Self-Critique")
        st.warning(critique)

        st.subheader("📝 Final Report")
        st.write(report)