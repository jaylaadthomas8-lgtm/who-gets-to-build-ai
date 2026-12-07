"""Week 5 smoke test: calls every API route once and times 200 predictions.
Run from the repository root:  python tests/smoke_test_api.py"""
import os, sys, time, statistics
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from fastapi.testclient import TestClient
from main import app
c = TestClient(app)
H = {"x-api-key": "dev-key-change-me"}
print("health:", c.get("/health").json())
sw = {"group": "Computer and mathematical occupations", "employed_thousands": 2254, "pct_women": 20.3,
      "pct_asian": 39.8, "pct_hispanic": 6.1, "median_weekly_earnings": 2506}
print("software developers:", c.post("/predict", json=sw, headers=H).json())
cs = dict(sw, employed_thousands=677, pct_women=29.1, pct_asian=14.0, pct_hispanic=9.2, median_weekly_earnings=1446)
print("computer support specialists:", c.post("/predict", json=cs, headers=H).json())
print("no key ->", c.post("/predict", json=sw).status_code)
print("bad key ->", c.post("/predict", json=sw, headers={"x-api-key": "nope"}).status_code)
print("bad input (pct_women=140) ->", c.post("/predict", json=dict(sw, pct_women=140), headers=H).status_code)
print("unknown group ->", c.post("/predict", json=dict(sw, group="Wizards"), headers=H).status_code)
t = []
for _ in range(200):
    s = time.perf_counter(); c.post("/predict", json=sw, headers=H); t.append((time.perf_counter() - s) * 1000)
t.sort(); print(f"latency over 200 requests: median {statistics.median(t):.1f} ms, p95 {t[189]:.1f} ms")
