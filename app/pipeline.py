"""Shared data loading and model builders for Week 6 testing (same data, target and features as Weeks 4-5)."""
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42
NUM = ["log_employed", "pct_women", "pct_asian", "pct_hispanic", "log_earnings"]
FEATURES = ["group"] + NUM
FORBIDDEN = ["pct_black", "pct_white", "underrep"]  # never allowed as inputs (target leakage)


import os
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_data(t11=os.path.join(DATA, "bls_cpsaat11_2025_raw.txt"),
              t39=os.path.join(DATA, "bls_cpsaat39_2025_earnings.txt")):
    rows, group, overall = [], None, None
    for line in open(t11, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or line.startswith("# "):
            continue
        p = line.split("|")
        if line.startswith("TOTAL|"):
            overall = [float(x) for x in p[2:]]
            continue
        if line.startswith("## "):
            group = p[0][3:]
            continue
        rows.append([p[0], group] + [np.nan if x == "-" else float(x) for x in p[1:]])
    df = pd.DataFrame(rows, columns=["occupation", "group", "employed", "pct_women", "pct_white",
                                     "pct_black", "pct_asian", "pct_hispanic"]).dropna(subset=["pct_black"])
    earn = pd.read_csv(t39, sep="|", comment="#", names=["occupation", "median_weekly_earnings"])
    df = df.merge(earn, on="occupation", how="left").reset_index(drop=True)
    cutoff = 0.8 * overall[3]
    df["underrep"] = (df["pct_black"] < cutoff).astype(int)
    df["log_employed"] = np.log(df["employed"])
    df["log_earnings"] = np.log(df["median_weekly_earnings"])
    df["earnings_missing"] = df["median_weekly_earnings"].isna()
    return df, cutoff


class GroupMedianEarnings(BaseEstimator, TransformerMixin):
    """Fills missing log_earnings with the median of the same occupation group, learned on the
    training fold only (falls back to the overall training median). Keeps a missing flag."""
    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.group_med_ = X.groupby("group")["log_earnings"].median().to_dict()
        self.overall_ = X["log_earnings"].median()
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        miss = X["log_earnings"].isna()
        X["earn_missing"] = miss.astype(float)
        fill = X["group"].map(self.group_med_).fillna(self.overall_)
        X.loc[miss, "log_earnings"] = fill[miss]
        return X


def model_a(seed=RANDOM_STATE, n_estimators=200):
    """Model A: the deployed v1 model from Weeks 4-5 (global median imputation)."""
    prep = ColumnTransformer([
        ("group", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["group"]),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), NUM)])
    return Pipeline([("prep", prep), ("model", RandomForestClassifier(
        n_estimators=n_estimators, max_depth=8, max_features="sqrt", min_samples_leaf=3,
        class_weight="balanced", random_state=seed, n_jobs=1))])


def model_b(seed=RANDOM_STATE, n_estimators=1000):
    """Model B: same forest settings, plus group-aware earnings imputation and 1,000 trees
    so predictions do not depend on the random seed."""
    prep = ColumnTransformer([
        ("group", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["group"]),
        ("num", StandardScaler(), NUM + ["earn_missing"])])
    return Pipeline([("fill", GroupMedianEarnings()), ("prep", prep), ("model", RandomForestClassifier(
        n_estimators=n_estimators, max_depth=8, max_features="sqrt", min_samples_leaf=3,
        class_weight="balanced", random_state=seed, n_jobs=1))])
