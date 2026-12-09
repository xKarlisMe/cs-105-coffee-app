'''Shared code used by BOTH the notebook (training) and the web app (prediction).
Keeping it in one importable file means the saved joblib pipeline can be loaded anywhere,
and the app builds lag features with exactly the same logic as training (no train/serve mismatch).'''
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FLAGS = ["is_weekend", "is_holiday", "dinagyang_period", "school_in_session", "promo_running"]


class QuantileClipper(BaseEstimator, TransformerMixin):
    '''Cap values at an upper quantile learned from TRAINING data only (winsorizing).'''
    def __init__(self, upper=0.99):
        self.upper = upper
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.hi_ = np.quantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self
    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=float), self.hi_)
    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def add_calendar_features(d):
    d = d.copy()
    d["month"] = d["date"].dt.month
    d["day_of_month"] = d["date"].dt.day
    d["week_of_year"] = d["date"].dt.isocalendar().week.astype(int)
    # Typical PH payday windows: 15th and end of month (+/- 1 day), plus first 2 days of the month
    d["is_payday_window"] = d["day_of_month"].isin([1, 2, 14, 15, 16, 29, 30, 31]).astype(int)
    return d


def add_lag_features(d, target="cups_sold"):
    d = d.sort_values(["branch", "date"]).copy()
    g = d.groupby("branch")[target]            # lags are computed PER BRANCH
    for k in (1, 7, 14):
        d[f"lag_{k}"] = g.shift(k)
    past = g.shift(1)                          # window ends YESTERDAY, never includes today
    d["rolling_mean_7"] = past.groupby(d["branch"]).transform(lambda s: s.rolling(7).mean())
    d["rolling_std_7"] = past.groupby(d["branch"]).transform(lambda s: s.rolling(7).std())
    return d


def build_features(d, target="cups_sold"):
    return add_lag_features(add_calendar_features(d), target)


def make_feature_row(history, features, branch, date, rainfall_mm, avg_temp_c,
                     is_holiday=0, dinagyang_period=0, school_in_session=1,
                     promo_running=0, nearby_event=0):
    '''Build ONE model-ready row. Lags/rolling stats are computed automatically from stored history,
    so the user only types simple fields. Raises ValueError with a plain-language message.'''
    date = pd.Timestamp(date).normalize()
    h = history.copy()
    h["date"] = pd.to_datetime(h["date"])
    if branch not in set(h["branch"]):
        raise ValueError(f"Unknown branch: {branch}.")
    # Use the same day-of-week spelling as the training data
    dow_map = (h.assign(d=h["date"].dt.dayofweek).groupby("d")["day_of_week"]
                 .agg(lambda s: s.mode().iloc[0]).to_dict())
    h = h[(h["branch"] == branch) & (h["date"] < date)]          # only the PAST is allowed
    needed = pd.date_range(date - pd.Timedelta(days=14), date - pd.Timedelta(days=1))
    if not set(needed).issubset(set(h["date"])):
        raise ValueError("Sales history for the 14 days before this date is missing, so the forecast "
                         "cannot be built. Choose a date no later than one day after the latest record.")
    new = pd.DataFrame([{"date": date, "branch": branch, "day_of_week": dow_map[date.dayofweek],
                         "is_weekend": int(date.dayofweek >= 5), "is_holiday": int(is_holiday),
                         "dinagyang_period": int(dinagyang_period), "school_in_session": int(school_in_session),
                         "rainfall_mm": float(rainfall_mm), "avg_temp_c": float(avg_temp_c),
                         "promo_running": int(promo_running), "nearby_event": nearby_event,
                         "cups_sold": np.nan}])
    full = build_features(pd.concat([h, new], ignore_index=True))
    return full[full["date"] == date].tail(1)[features]


def predict_one(bundle, history, **kwargs):
    row = make_feature_row(history, bundle["features"], **kwargs)
    return float(bundle["pipeline"].predict(row)[0])
