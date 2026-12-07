"""Week 6 automated tests: data checks, leakage guard, model quality floor, reproducibility, and API behavior.
Run from the repository root with:  python -m pytest -v tests/"""
import os, sys, math
import numpy as np, pandas as pd, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app")); sys.path.insert(0, os.path.join(ROOT, "src")); os.chdir(ROOT)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from pipeline import load_data, model_a, model_b, FEATURES, FORBIDDEN

df, cutoff = load_data()
X, y = df[FEATURES], df["underrep"]

# ---------- data tests ----------
def test_row_count_and_no_duplicates():
    assert len(df) == 366
    assert df["occupation"].is_unique

def test_percentages_in_range():
    for c in ["pct_women", "pct_asian", "pct_hispanic", "pct_black"]:
        s = df[c].dropna(); assert s.between(0, 100).all(), c

def test_cutoff_is_four_fifths_rule():
    assert math.isclose(cutoff, 10.16, abs_tol=1e-9)

def test_target_matches_definition():
    assert ((df["pct_black"] < cutoff).astype(int) == df["underrep"]).all()

def test_only_earnings_can_be_missing():
    assert X.drop(columns=["log_earnings"]).notna().all().all()
    assert df["earnings_missing"].sum() == 38

# ---------- leakage guard ----------
def test_no_target_leakage_in_features():
    assert not set(FEATURES) & set(FORBIDDEN)

# ---------- model quality ----------
@pytest.mark.parametrize("builder", [model_a, model_b])
def test_beats_majority_guess(builder):
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    auc = cross_val_score(builder(n_estimators=200), X, y, cv=cv, scoring="roc_auc").mean()
    assert auc > 0.70  # majority-class guess = 0.50

def test_same_seed_same_predictions():
    p1 = model_b(n_estimators=200).fit(X, y).predict_proba(X)[:, 1]
    p2 = model_b(n_estimators=200).fit(X, y).predict_proba(X)[:, 1]
    assert np.array_equal(p1, p2)

def test_group_imputation_uses_training_data_only():
    m = model_b(n_estimators=50).fit(X.iloc[:300], y.iloc[:300])
    fill = m.named_steps["fill"]
    expected = X.iloc[:300].groupby("group")["log_earnings"].median().to_dict()
    assert fill.group_med_ == expected

def test_missing_earnings_row_is_filled_not_dropped():
    m = model_b(n_estimators=50).fit(X, y)
    row = X[df["earnings_missing"]].iloc[[0]]
    p = m.predict_proba(row)[0, 1]
    assert 0.0 <= p <= 1.0

# ---------- API tests ----------
from fastapi.testclient import TestClient
from main import app
client = TestClient(app)
H = {"x-api-key": "dev-key-change-me"}
SW = {"group": "Computer and mathematical occupations", "employed_thousands": 2254, "pct_women": 20.3,
      "pct_asian": 39.8, "pct_hispanic": 6.1, "median_weekly_earnings": 2506}

def test_health_reports_new_version():
    assert client.get("/health").json()["model_version"] == "1.1.0"

def test_predict_valid():
    r = client.post("/predict", json=SW, headers=H)
    assert r.status_code == 200 and 0 <= r.json()["probability"] <= 1

def test_predict_without_earnings():
    r = client.post("/predict", json={k: v for k, v in SW.items() if k != "median_weekly_earnings"}, headers=H)
    assert r.status_code == 200 and "Earnings missing" in r.json()["note"]

@pytest.mark.parametrize("payload,headers,code", [
    (SW, {}, 422), (SW, {"x-api-key": "nope"}, 401),
    (dict(SW, pct_women=140), H, 422), (dict(SW, group="Wizards"), H, 422),
    (dict(SW, employed_thousands=-5), H, 422)])
def test_predict_rejects_bad_requests(payload, headers, code):
    assert client.post("/predict", json=payload, headers=headers).status_code == code
