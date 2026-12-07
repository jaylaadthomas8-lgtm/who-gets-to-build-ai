"""Week 5: rebuilds the Week 4 optimized model (tuned random forest, baseline features + earnings)
and saves it as one file the API can load (model v1.0.0). Week 6 replaced it with v1.1.0 (export_v2.py)."""
import os, joblib, sklearn
from pipeline import load_data, model_a, FEATURES
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df, _ = load_data()
model = model_a().fit(df[FEATURES], df["underrep"])
joblib.dump({"model": model, "groups": sorted(df["group"].unique()), "features": FEATURES, "version": "1.0.0",
             "trained_on": "BLS CPS 2025 Tables 11 and 39", "sklearn": sklearn.__version__},
            os.path.join(ROOT, "app", "model_v1.joblib"))
print("saved app/model_v1.joblib")
