# Who Gets to Build AI?
### Predicting where Black workers are underrepresented in U.S. occupations

**Jayla Thomas** · MSAI-699-B01 Capstone · University of the Cumberlands · Instructor: Gamini Bulumulle · Fall 2026

My capstone asks one question: who actually gets to build AI? This repository holds the code for a machine learning model that predicts which U.S. occupations underrepresent Black workers, using only public Bureau of Labor Statistics data. I built a baseline, optimized it, deployed it as an API, and then tested it hard to see where it breaks.

---

## The problem
An occupation is labeled **underrepresented** when its Black share is below 80% of the Black share of all workers: 0.8 × 12.7% = **10.16%**. That cutoff comes from the four-fifths rule in the federal Uniform Guidelines on Employee Selection Procedures. 161 of 366 occupations (44%) fall below it.

The model never sees percent Black (the target) or percent White (close to 100 minus percent Black, so it would leak the answer).

## Data
| File | Source | What it has |
|---|---|---|
| `data/bls_cpsaat11_2025_raw.txt` | BLS CPS Table 11, 2025 annual averages | 366 occupations: employment and % women, White, Black, Asian, Hispanic |
| `data/bls_cpsaat39_2025_earnings.txt` | BLS CPS Table 39, 2025 annual averages | Median weekly earnings (matched for 328 occupations) |

Both are public: https://www.bls.gov/cps/cpsaat11.htm and https://www.bls.gov/cps/cpsaat39.htm

## Repository layout
```
who-gets-to-build-ai/
├── README.md
├── requirements.txt
├── Dockerfile                      # container spec for the API
├── data/                           # BLS CPS Tables 11 and 39 (2025)
├── notebooks/
│   ├── 01_baseline_model.ipynb     # Week 3: logistic regression baseline vs. dummy and random forest
│   ├── 02_model_optimization.ipynb # Week 4: feature experiments, nested-CV tuning of 4 models, SHAP
│   ├── 03_deployment.ipynb         # Week 5: export the model, FastAPI service, smoke test
│   ├── 04_testing_and_debugging.ipynb  # Week 6: A/B test, error analysis, seed and leakage checks
│   └── 05_demo.ipynb               # Week 8: live demo (opens and runs in Google Colab)
├── src/
│   ├── pipeline.py                 # data loading, features, Model A (v1.0) and Model B (v1.1)
│   ├── train_and_export_v1.py      # Week 5: saves app/model_v1.joblib
│   ├── export_v2.py                # Week 6: saves app/model_v1_1.joblib (served model)
│   └── analysis.py                 # Week 6 analysis as a script (writes results/week6/)
├── app/
│   ├── main.py                     # FastAPI service: GET /health, POST /predict
│   ├── pipeline.py                 # needed to load the saved model's custom transformer
│   ├── model_v1_1.joblib           # served model, v1.1.0
│   └── requirements.txt
├── tests/
│   ├── test_model.py               # 19 pytest tests: data, leakage guard, quality floor, reproducibility, API
│   └── smoke_test_api.py           # Week 5 route-by-route check plus latency
│   └── results/                    # Week 3 and 4 outputs (metrics, SHAP plots, confusion matrices)
├── results/                        # Week 5 smoke test and Week 6 test results
└── docs/                           # final report and presentation
```

## Live demo
Open the demo in Google Colab and click **Runtime › Run all**:
https://colab.research.google.com/github/jaylaadthomas8-lgtm/who-gets-to-build-ai/blob/main/notebooks/05_demo.ipynb

## How to run it
```bash
pip install -r requirements.txt

# notebooks, in order
jupyter notebook notebooks/

# Week 6 analysis as a script
python src/analysis.py

# automated tests (all 19 should pass)
python -m pytest -v tests/

# run the API locally
cd app && uvicorn main:app --port 8080
# then POST to http://localhost:8080/predict with header  x-api-key: dev-key-change-me
```

Example request:
```json
{"group": "Computer and mathematical occupations", "employed_thousands": 2254,
 "pct_women": 20.3, "pct_asian": 39.8, "pct_hispanic": 6.1, "median_weekly_earnings": 2506}
```

## Methodology
* **Evaluation:** 5-fold stratified cross-validation repeated 10 times (seed 42), plus the same 20% held-out test set (74 occupations) at every stage. Metrics are for the underrepresented class.
* **Week 3, baseline:** logistic regression with balanced class weights.
* **Week 4, optimization:** tested earnings, job-level flags, and gender imbalance; tuned logistic regression, random forest, gradient boosting, and an MLP with nested cross-validation; explained the winner with SHAP.
* **Week 5, deployment:** FastAPI service with API-key auth, Pydantic validation, and a research-use note on every prediction.
* **Week 6, testing:** A/B test with the corrected resampled t test, out-of-fold error analysis, seed stability, a 100-shuffle label-permutation test, and a pytest suite.

## Results
| Held-out test set | Baseline (Week 3) | Optimized random forest (Week 4) |
|---|---|---|
| Accuracy | .635 | **.676** |
| Precision | .588 | **.629** |
| Recall | .606 | **.667** |
| F1 | .597 | **.647** |
| ROC AUC | .710 | **.775** |

*Held-out numbers are from my Week 4 report. Rebuilding notebook 02 in a fresh environment with current library versions gives the same baseline and a slightly different tuned forest (cross-validated ROC AUC .771 vs. .772; held-out accuracy .703, F1 .686, ROC AUC .780), because the grid search lands on a slightly different setting. Weeks 3 and 6 reproduce exactly.*

* **Pay was the strongest signal.** Software developers (5.4% Black, $2,506 a week) score .75; computer support specialists (13.1% Black, $1,446 a week) score .40.
* **Reliability:** the v1.1.0 model ties v1.0.0 on accuracy but cuts seed-dependent labels from 42 to 16 and catches 9 of 18 underrepresented occupations without earnings (vs. 7).
* **No leakage:** real labels score ROC AUC .774 vs. .501 on shuffled labels (p = .0099).
* **Where it breaks:** occupations within 2 points of the cutoff are wrong 48% of the time.

## Limitations
This model describes occupations, not people. Use it to point workforce programs toward occupations worth a closer look, never to judge a candidate or justify a hiring decision. CPS Table 11 reports race and sex separately, so Black women can't be studied directly here. That is the next step, using IPUMS CPS microdata.
