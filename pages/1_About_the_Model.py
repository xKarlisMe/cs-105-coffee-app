import pandas as pd
import streamlit as st
from app_utils import AppError, BASE, load_bundle, load_history

st.set_page_config(page_title="About the Model", page_icon="ℹ️", layout="centered")
st.title("ℹ️ About the Model")

try:
    bundle, history = load_bundle(), load_history()
except AppError as e:
    st.error(str(e)); st.stop()

DESC = {
    "Ridge": "Ridge Regression is a linear model with a penalty that keeps coefficients small. It is simple, fast and easy to interpret.",
    "RandomForest": "Random Forest averages hundreds of decision trees, each trained on a random slice of the data. It captures non-linear effects such as holiday spikes.",
    "XGBoost": "XGBoost builds trees one after another, each correcting the previous trees' mistakes. It is often the most accurate on tabular data.",
}
st.subheader("Chosen algorithm")
st.write(f"**{bundle['model_name']}**. " + DESC.get(bundle["model_name"], ""))
st.caption("Chosen because it had the lowest MAE on the validation months (Jul to Sep 2025) among the models compared.")

st.subheader("Held-out test results (Oct to Dec 2025)")
m = bundle["test_metrics"]
c = st.columns(4)
c[0].metric("MAE", f"{m['MAE']:.2f} cups"); c[1].metric("RMSE", f"{m['RMSE']:.2f} cups")
c[2].metric("R²", f"{m['R2']:.3f}"); c[3].metric("MAPE", f"{m['MAPE_%']:.1f}%")
st.caption("MAE is the average miss in cups. MAPE is the average miss as a percent of actual sales. "
           "R² is the share of day-to-day variation the model explains.")
tt = BASE / "models" / "test_table.csv"
if tt.exists():
    with st.expander("Comparison with the other models and the naive baseline"):
        st.dataframe(pd.read_csv(tt, index_col=0).round(2))

st.subheader("Dataset notes")
st.warning("**Synthetic data.** `S4_iloilo_coffee_shop_daily_sales.csv` is simulated. Patterns here describe the simulation, not real Iloilo shops.")
st.write(f"- {len(history):,} daily records across {len(bundle['branches'])} branches ({', '.join(bundle['branches'])}), "
         f"{history.date.min():%b %Y} to {history.date.max():%b %Y}.\n"
         "- Target: `cups_sold`. Revenue was excluded because it is nearly a copy of the target (data leakage).\n"
         "- Time-based split: train to Jun 2025, validate Jul to Sep 2025, test Oct to Dec 2025. No random splitting.\n"
         "- Lag features (yesterday, 7 and 14 days ago, 7-day average) are calculated automatically from stored history.")

st.subheader("Limitations")
st.write("- This is a **1-day-ahead** forecast. It needs the previous days' actual sales.\n"
         "- The model has only seen simulated patterns, so real-world accuracy is unknown.\n"
         "- The stored history does not update itself. A real deployment needs a daily data feed.\n"
         "- Forecasts are daily totals, not hourly. Do not use them alone to schedule individual workers' hours.")
