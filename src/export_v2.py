"""Retrains Model B (the Week 6 reliability fixes) on all 366 occupations and saves it for the API as v1.1.0."""
import os, joblib, sklearn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from pipeline import load_data, model_b, FEATURES
df, _ = load_data()
m = model_b().fit(df[FEATURES], df["underrep"])
joblib.dump({"model": m, "groups": sorted(df["group"].unique()), "features": FEATURES, "version": "1.1.0",
             "trained_on": "BLS CPS 2025 Tables 11 and 39", "sklearn": sklearn.__version__}, os.path.join(ROOT, "app", "model_v1_1.joblib"))
print("saved app/model_v1_1.joblib")
