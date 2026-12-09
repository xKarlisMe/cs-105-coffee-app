"""Iloilo Coffee Shop Demand Forecaster (synthetic data). Run: streamlit run app.py"""
import logging
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app_utils import AppError, build_advice, explain_prediction, load_bundle, load_history, validate_inputs
from coffee_features import make_feature_row

logging.basicConfig(level=logging.INFO)
st.set_page_config(page_title="Iloilo Coffee Demand Forecaster", page_icon="☕", layout="centered")

st.title("☕ Daily Cups Forecast")
st.caption("Tomorrow's demand for branch managers and operations planners in Iloilo City.")
st.info("**Synthetic data demo.** The model was trained on a simulated dataset, not real shop records. "
        "Use it to learn how forecasting works, not to make real staffing decisions.")

try:
    bundle, history = load_bundle(), load_history()
except AppError as e:
    st.error(str(e)); st.stop()

last_date = history["date"].max().normalize()
min_date = history["date"].min().normalize() + pd.Timedelta(days=14)
max_date = last_date + pd.Timedelta(days=1)

with st.form("inputs"):
    c1, c2 = st.columns(2)
    branch = c1.selectbox("Branch *", bundle["branches"])
    date = c2.date_input("Date *", value=max_date.date(), min_value=min_date.date(), max_value=max_date.date(),
                         help="1-day-ahead forecast. Past dates work too (demo mode) and show the actual value.")
    c3, c4 = st.columns(2)
    rain = c3.number_input("Rainfall forecast (mm) *", min_value=0.0, max_value=150.0, value=0.0, step=1.0)
    temp = c4.number_input("Average temperature (°C) *", min_value=15.0, max_value=45.0, value=30.0, step=0.5)
    st.markdown("**Day conditions**")
    f1, f2, f3 = st.columns(3)
    holiday = f1.checkbox("Holiday")
    dinagyang = f2.checkbox("Dinagyang period")
    school = f3.checkbox("School in session", value=True)
    f4, f5 = st.columns(2)
    promo = f4.checkbox("Promo running")
    if bundle["event_is_category"]:
        event = f5.selectbox("Nearby event", bundle["event_categories"])
    else:
        event = int(f5.checkbox("Nearby event"))
    submitted = st.form_submit_button("Forecast", type="primary")

if submitted:
    errors, warns = validate_inputs(bundle, history, branch, date, rain, temp, dinagyang)
    for w in warns:
        st.warning(w)
    if errors:
        for e in errors:
            st.error(e)
    else:
        try:
            row = make_feature_row(history, bundle["features"], branch=branch, date=date, rainfall_mm=rain,
                                   avg_temp_c=temp, is_holiday=int(holiday), dinagyang_period=int(dinagyang),
                                   school_in_session=int(school), promo_running=int(promo), nearby_event=event)
            pred = float(bundle["pipeline"].predict(row)[0])
            mae = bundle["test_metrics"]["MAE"]
            h = history[(history.branch == branch) & (history.date < pd.Timestamp(date))].tail(28)
            adv = build_advice(pred, mae, h["cups_sold"].mean())

            st.subheader(f"{branch} · {pd.Timestamp(date):%A, %b %d, %Y}")
            m1, m2 = st.columns(2)
            m1.metric("Predicted cups sold", f"{pred:,.0f}", f"{adv['pct']:+.0f}% vs last 28 days")
            m2.metric("Typical error", f"± {mae:,.0f} cups", help="Mean absolute error on the held-out test set.")
            actual = history[(history.branch == branch) & (history.date == pd.Timestamp(date))]
            if not actual.empty:
                st.caption(f"Demo mode: the dataset's actual value for this day is **{int(actual.cups_sold.iloc[0]):,}** cups.")

            st.success(f"**{adv['level']}.** Prepare supplies for about **{adv['stock']:,} cups** "
                       f"(forecast plus a typical-error buffer). {adv['staff']}")
            st.caption("Planning aid only. In a real shop, combine this with the team's judgment, especially "
                       "before changing anyone's hours.")

            st.markdown("#### Why this forecast?")
            top, base = explain_prediction(bundle, row)
            if top is None:
                st.info("A detailed explanation isn't available for this prediction.")
            else:
                fig, ax = plt.subplots(figsize=(6, 3))
                t = top.iloc[::-1]
                ax.barh(t.index, t["cups"], color=["#2e8b57" if v >= 0 else "#c0392b" for v in t["cups"]])
                ax.axvline(0, color="k", lw=0.8)
                ax.set_xlabel(f"Effect on forecast, in cups (average day ≈ {base:,.0f})")
                plt.tight_layout(); st.pyplot(fig); plt.close(fig)
                ups, downs = top[top.cups > 0], top[top.cups < 0]
                parts = []
                if len(ups): parts.append(f"**{ups.index[0]}** pushed it up by about {ups.cups.iloc[0]:,.0f} cups")
                if len(downs): parts.append(f"**{downs.index[0]}** pulled it down by about {abs(downs.cups.iloc[0]):,.0f} cups")
                if parts: st.write("The biggest factors: " + ", and ".join(parts) + ".")
                st.caption("Green bars raise the forecast, red bars lower it.")

            with st.expander("Sales history used (calculated automatically)"):
                r = row.iloc[0]
                st.write(f"Yesterday: **{r['lag_1']:.0f}** · 7 days ago: **{r['lag_7']:.0f}** · "
                         f"14 days ago: **{r['lag_14']:.0f}** · last 7-day average: **{r['rolling_mean_7']:.1f}** cups")
        except ValueError as e:
            st.error(str(e))
        except Exception:
            logging.exception("Prediction failed")
            st.error("Sorry, something went wrong while making the forecast. Please check your inputs and try again.")
