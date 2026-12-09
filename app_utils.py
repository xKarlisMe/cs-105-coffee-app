"""Helper functions for the Streamlit app: loading, validation, advice, explanation."""
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "coffee_pipeline.joblib"
HISTORY_PATH = BASE / "data" / "history.csv"
log = logging.getLogger("coffee_app")

FRIENDLY = {
    "lag_1": "Yesterday's sales", "lag_7": "Sales 7 days ago", "lag_14": "Sales 14 days ago",
    "rolling_mean_7": "Last 7-day average", "rolling_std_7": "Recent sales swings",
    "rainfall_mm": "Rainfall", "avg_temp_c": "Temperature", "is_holiday": "Holiday",
    "dinagyang_period": "Dinagyang period", "school_in_session": "School in session",
    "promo_running": "Promo running", "nearby_event": "Nearby event", "is_weekend": "Weekend",
    "is_payday_window": "Payday window", "month": "Month of year", "day_of_month": "Day of month",
    "week_of_year": "Week of year", "branch": "Branch", "day_of_week": "Day of week",
}


class AppError(Exception):
    """Friendly, user-facing error (never shows a traceback)."""


@st.cache_resource(show_spinner="Loading model...")
def load_bundle():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        raise AppError("The model file is missing. Copy models/coffee_pipeline.joblib from the notebook output into this app.")
    except Exception as exc:  # version mismatch, corrupted file, etc.
        log.exception("Model load failed")
        raise AppError("The model file could not be loaded. Make sure scikit-learn and xgboost versions in "
                       "requirements.txt match the notebook that trained it.") from exc


@st.cache_data(show_spinner=False)
def load_history():
    try:
        h = pd.read_csv(HISTORY_PATH, parse_dates=["date"])
    except FileNotFoundError:
        raise AppError("The sales history file is missing. Copy data/history.csv from the notebook output into this app.")
    return h.sort_values(["branch", "date"]).reset_index(drop=True)


def validate_inputs(bundle, history, branch, date, rainfall_mm, avg_temp_c, dinagyang):
    """Return (errors, warnings). Errors block the prediction; warnings do not."""
    errors, warnings = [], []
    lim = bundle["limits"]
    if not branch or branch not in bundle["branches"]:
        errors.append("Please choose a branch from the list.")
    if date is None:
        errors.append("Please choose a date.")
    else:
        last = history["date"].max().normalize()
        first = history["date"].min().normalize() + pd.Timedelta(days=14)
        d = pd.Timestamp(date)
        if d > last + pd.Timedelta(days=1):
            errors.append(f"This is a 1-day-ahead forecast. The latest sales record is {last:%b %d, %Y}, "
                          f"so the latest forecastable date is {last + pd.Timedelta(days=1):%b %d, %Y}.")
        elif d < first:
            errors.append(f"The earliest date with enough history is {first:%b %d, %Y}.")
    if rainfall_mm is None or not (0 <= rainfall_mm <= 150):
        errors.append("Rainfall must be a number between 0 and 150 mm.")
    elif rainfall_mm > lim["rain_max_train"]:
        warnings.append(f"Rainfall above {lim['rain_max_train']:.0f} mm is beyond anything the model saw in training, "
                        "so treat this forecast with extra caution.")
    if avg_temp_c is None or not (15 <= avg_temp_c <= 45):
        errors.append("Average temperature must be between 15 and 45 °C.")
    elif not (lim["temp_min_train"] - 2 <= avg_temp_c <= lim["temp_max_train"] + 2):
        warnings.append("This temperature is outside the range seen in training data.")
    if dinagyang and date is not None and pd.Timestamp(date).month not in (1, 2):
        warnings.append("Dinagyang is normally in January, but you ticked it for another month. Double-check.")
    return errors, warnings


def build_advice(pred, mae, recent_avg):
    """Turn a number into plain-language planning guidance."""
    stock = int(np.ceil(pred + mae))
    ratio = pred / recent_avg if recent_avg else 1.0
    pct = (ratio - 1) * 100
    if ratio >= 1.15:
        level, staff = "Busier than usual", "Consider adding one extra barista during your usual peak hours."
    elif ratio <= 0.85:
        level, staff = "Quieter than usual", "A standard shift plan should be enough. Avoid over-preparing milk and other perishables."
    else:
        level, staff = "Typical day", "Your standard shift plan should fit."
    return {"level": level, "pct": pct, "stock": stock, "staff": staff}


@st.cache_resource(show_spinner=False)
def _get_explainer(_model):
    import shap
    return shap.TreeExplainer(_model)


def explain_prediction(bundle, row, top_n=6):
    """Per-prediction feature contributions in cups. Returns (DataFrame, base_value) or (None, None)."""
    try:
        pipe = bundle["pipeline"]
        prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
        Xt = prep.transform(row)
        names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
        if hasattr(model, "coef_"):                      # Ridge baseline
            contrib, base = np.ravel(model.coef_) * Xt[0], float(model.intercept_)
        else:                                            # Random Forest / XGBoost
            ex = _get_explainer(model)
            contrib = np.asarray(ex.shap_values(Xt))[0]
            base = float(np.ravel(ex.expected_value)[0])
        grouped = {}
        for n, c in zip(names, contrib):
            key = next((cc for cc in bundle["cat_cols"] if n.startswith(cc + "_")), n)   # merge one-hot columns
            grouped[key] = grouped.get(key, 0.0) + float(c)
        s = pd.Series(grouped)
        s.index = [FRIENDLY.get(i, i) for i in s.index]
        top = s.reindex(s.abs().sort_values(ascending=False).index).head(top_n)
        return top.rename("cups").to_frame(), base
    except Exception:
        log.exception("Explanation failed")
        return None, None
