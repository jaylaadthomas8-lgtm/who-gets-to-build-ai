"""Occupational Representation API (Week 5 prototype, updated in Week 6 to serve model v1.1.0).
Serves the Week 4 model: predicts whether an occupation underrepresents Black workers
(Black share below 80% of the all-worker share) from occupation-level statistics only."""
import math, os, time
import sys
import joblib
sys.path.insert(0, os.path.dirname(__file__))  # so joblib can find pipeline.GroupMedianEarnings
import pandas as pd
from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel, Field

bundle = joblib.load(os.path.join(os.path.dirname(__file__), "model_v1_1.joblib"))
MODEL, GROUPS = bundle["model"], set(bundle["groups"])
API_KEY = os.environ.get("API_KEY", "dev-key-change-me")

app = FastAPI(title="Occupational Representation API", version=bundle["version"])

class OccupationIn(BaseModel):
    group: str = Field(..., description="BLS occupation group, e.g. 'Computer and mathematical occupations'")
    employed_thousands: float = Field(..., gt=0, le=200000)
    pct_women: float = Field(..., ge=0, le=100)
    pct_asian: float = Field(..., ge=0, le=100)
    pct_hispanic: float = Field(..., ge=0, le=100)
    median_weekly_earnings: float | None = Field(None, gt=0, le=20000)

class PredictionOut(BaseModel):
    underrepresented: bool
    probability: float
    model_version: str
    note: str

def check_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

@app.get("/health")
def health():
    return {"status": "ok", "model_version": bundle["version"], "trained_on": bundle["trained_on"]}

@app.post("/predict", response_model=PredictionOut, dependencies=[Depends(check_key)])
def predict(occ: OccupationIn):
    if occ.group not in GROUPS:
        raise HTTPException(status_code=422, detail="Unknown occupation group")
    row = pd.DataFrame([{
        "group": occ.group, "log_employed": math.log(occ.employed_thousands),
        "pct_women": occ.pct_women, "pct_asian": occ.pct_asian, "pct_hispanic": occ.pct_hispanic,
        "log_earnings": math.log(occ.median_weekly_earnings) if occ.median_weekly_earnings else float("nan")}])
    p = float(MODEL.predict_proba(row)[0, 1])
    note = ("Occupation-level estimate for workforce research only. Not for decisions about individuals.")
    if occ.median_weekly_earnings is None:
        note += " Earnings missing: the model misses far more underrepresented occupations in this case."
    return PredictionOut(underrepresented=p >= 0.5, probability=round(p, 3),
                         model_version=bundle["version"], note=note)
