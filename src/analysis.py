"""Week 6: testing, error analysis and reliability checks for the occupational representation model."""
import json, os, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, cross_validate,
                                     cross_val_predict, train_test_split, permutation_test_score)
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             brier_score_loss, confusion_matrix)
from pipeline import load_data, model_a, model_b, FEATURES, RANDOM_STATE

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.makedirs("results/week6", exist_ok=True)
df, cutoff = load_data()
X, y = df[FEATURES], df["underrep"]
out = {"n": len(df), "pos_rate": float(y.mean()), "cutoff": cutoff,
       "missing_earnings": int(df.earnings_missing.sum())}
print(out)

# ---------------- 1. A/B test with repeated cross-validation ----------------
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
SC = ["accuracy", "precision", "recall", "f1", "roc_auc", "neg_brier_score"]
res = {}
for name, m in [("A", model_a()), ("B", model_b())]:
    r = cross_validate(m, X, y, cv=cv, scoring=SC, n_jobs=4)
    res[name] = {k: r["test_" + k] for k in SC}
    res[name]["brier"] = -res[name].pop("neg_brier_score")

def corrected_t(a, b, n_train_frac=0.8, k=50):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated CV."""
    d = np.asarray(b) - np.asarray(a)
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / k + (1 - n_train_frac) / n_train_frac) * var) if var > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return d.mean(), t, p

ab_rows = []
for met in ["accuracy", "precision", "recall", "f1", "roc_auc", "brier"]:
    diff, t, p = corrected_t(res["A"][met], res["B"][met])
    ab_rows.append({"metric": met, "A_mean": res["A"][met].mean(), "A_sd": res["A"][met].std(ddof=1),
                    "B_mean": res["B"][met].mean(), "B_sd": res["B"][met].std(ddof=1),
                    "diff_B_minus_A": diff, "t": t, "p": p})
ab = pd.DataFrame(ab_rows); ab.to_csv("results/week6/ab_test_cv.csv", index=False)
print("\nA/B test (50 folds)\n", ab.round(4).to_string(index=False))

# dummy baseline for reference
from sklearn.dummy import DummyClassifier
r = cross_validate(DummyClassifier(strategy="most_frequent"), X, y, cv=cv, scoring=["accuracy"])
out["dummy_acc"] = float(r["test_accuracy"].mean())

# ---------------- 2. Held-out test set (same 80/20 split as Weeks 3-4) ----------------
idx_tr, idx_te = train_test_split(df.index, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
ho = []
preds = {}
for name, m in [("A", model_a()), ("B", model_b())]:
    m.fit(X.loc[idx_tr], y.loc[idx_tr])
    p = m.predict_proba(X.loc[idx_te])[:, 1]; yh = (p >= 0.5).astype(int); preds[name] = yh
    yt = y.loc[idx_te]
    ho.append({"model": name, "accuracy": accuracy_score(yt, yh), "precision": precision_score(yt, yh),
               "recall": recall_score(yt, yh), "f1": f1_score(yt, yh), "roc_auc": roc_auc_score(yt, p),
               "brier": brier_score_loss(yt, p)})
ho = pd.DataFrame(ho); ho.to_csv("results/week6/heldout_test.csv", index=False)
yt = y.loc[idx_te].values
a_right, b_right = preds["A"] == yt, preds["B"] == yt
n01, n10 = int((a_right & ~b_right).sum()), int((~a_right & b_right).sum())
mcn_p = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
out.update({"heldout_n": len(idx_te), "mcnemar_A_only_right": n01, "mcnemar_B_only_right": n10, "mcnemar_p": mcn_p})
print("\nHeld-out\n", ho.round(3).to_string(index=False), "\nMcNemar", n01, n10, round(mcn_p, 3))

# ---------------- 3. Error analysis on out-of-fold predictions (model A, 10 repeats) ----------------
probs = []
for rep in range(10):
    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE + rep)
    probs.append(cross_val_predict(model_a(), X, y, cv=skf, method="predict_proba", n_jobs=4)[:, 1])
df["oof_prob_A"] = np.mean(probs, axis=0)
df["pred_A"] = (df.oof_prob_A >= 0.5).astype(int)
df["error"] = np.where(df.pred_A == df.underrep, "correct",
                       np.where(df.pred_A == 1, "false positive", "false negative"))
cm = confusion_matrix(df.underrep, df.pred_A)
out["oof_confusion"] = cm.tolist()

df["dist"] = (df.pct_black - cutoff).abs()
df["dist_bin"] = pd.cut(df.dist, [-0.01, 2, 5, 100], labels=["within 2 pts", "2 to 5 pts", "over 5 pts"])
by_dist = df.groupby("dist_bin", observed=True).apply(
    lambda g: pd.Series({"n": len(g), "error_rate": (g.error != "correct").mean()})).reset_index()
by_miss = df.groupby("earnings_missing").apply(lambda g: pd.Series({
    "n": len(g), "error_rate": (g.error != "correct").mean(),
    "recall": ((g.pred_A == 1) & (g.underrep == 1)).sum() / max((g.underrep == 1).sum(), 1),
    "n_underrep": int((g.underrep == 1).sum())})).reset_index()
df["size_bin"] = pd.qcut(df.employed, 3, labels=["small", "medium", "large"])
by_size = df.groupby("size_bin", observed=True).apply(
    lambda g: pd.Series({"n": len(g), "error_rate": (g.error != "correct").mean()})).reset_index()
by_group = df.groupby("group").apply(lambda g: pd.Series({
    "n": len(g), "errors": int((g.error != "correct").sum()), "error_rate": (g.error != "correct").mean(),
    "fp": int((g.error == "false positive").sum()), "fn": int((g.error == "false negative").sum())})
    ).reset_index().sort_values("error_rate", ascending=False)
for name, t in [("by_distance", by_dist), ("by_missing_earnings", by_miss), ("by_size", by_size), ("by_group", by_group)]:
    t.to_csv(f"results/week6/errors_{name}.csv", index=False); print(f"\n{name}\n", t.round(3).to_string(index=False))

conf = df[df.error != "correct"].assign(conf=lambda d: (d.oof_prob_A - 0.5).abs()) \
    .sort_values("conf", ascending=False)[["occupation", "group", "pct_black", "median_weekly_earnings",
                                            "oof_prob_A", "error"]].head(12)
conf.to_csv("results/week6/most_confident_errors.csv", index=False)
print("\nMost confident errors\n", conf.round(3).to_string(index=False))
df[["occupation", "group", "employed", "pct_black", "median_weekly_earnings", "underrep",
    "oof_prob_A", "pred_A", "error"]].to_csv("results/week6/oof_predictions_modelA.csv", index=False)

# ---------------- 4. Seed stability (reproducibility) ----------------
skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
stab = {}
for name, builder in [("A", model_a), ("B", model_b)]:
    labels = np.array([(cross_val_predict(builder(seed=s), X, y, cv=skf, method="predict_proba",
                                          n_jobs=4)[:, 1] >= 0.5).astype(int) for s in range(10)])
    flips = (labels.min(0) != labels.max(0))
    f1s = [f1_score(y, l) for l in labels]
    stab[name] = {"occupations_that_flip": int(flips.sum()), "f1_min": min(f1s), "f1_max": max(f1s)}
    if name == "A":
        df["flips_A"] = flips
out["seed_stability"] = stab
print("\nSeed stability", stab)
print("flipping occupations are near cutoff (median dist):",
      df.loc[df.flips_A, "dist"].median(), "vs all", df.dist.median())
out["flip_median_dist"] = float(df.loc[df.flips_A, "dist"].median())

# missing-earnings recall, A vs B (OOF, same folds)
pb = np.mean([cross_val_predict(model_b(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE + r),
                                method="predict_proba", n_jobs=4)[:, 1] for r in range(3)], axis=0)
pa = np.mean(probs[:3], axis=0)
m = df.earnings_missing & (y == 1)
out["missing_recall_A"] = float((pa[m] >= .5).mean()); out["missing_recall_B"] = float((pb[m] >= .5).mean())
out["missing_n_underrep"] = int(m.sum())
print("missing-earnings recall A vs B:", out["missing_recall_A"], out["missing_recall_B"])

# ---------------- 5. Leakage / sanity check: label permutation test ----------------
score, perm, pval = permutation_test_score(model_a(), X, y, scoring="roc_auc",
                                           cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
                                           n_permutations=100, random_state=RANDOM_STATE, n_jobs=4)
out["perm"] = {"real_auc": score, "shuffled_mean": float(perm.mean()), "shuffled_max": float(perm.max()), "p": pval}
print("\nPermutation test", out["perm"])

# ---------------- Figures ----------------
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.scatter(df.pct_black, df.oof_prob_A, c=np.where(df.error == "correct", "#9aa5b1", "#c0392b"), s=14, alpha=.8)
ax.axvline(cutoff, ls="--", c="k", lw=1); ax.axhline(.5, ls=":", c="k", lw=1)
ax.set_xlabel("Percent Black workers in occupation"); ax.set_ylabel("Predicted probability\n(underrepresented)")
ax.set_xlim(0, 40); ax.text(cutoff + .4, .95, "10.16% cutoff", fontsize=8)
ax.scatter([], [], c="#c0392b", s=14, label="misclassified"); ax.scatter([], [], c="#9aa5b1", s=14, label="correct")
ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, .88)); fig.tight_layout()
fig.savefig("results/week6/fig_errors_vs_cutoff.png", dpi=200)

fig, ax = plt.subplots(figsize=(5, 2.8))
ax.hist(perm, bins=20, color="#9aa5b1"); ax.axvline(score, c="#c0392b", lw=2, label=f"real labels AUC = {score:.3f}")
ax.set_xlabel("ROC AUC"); ax.set_ylabel("Count"); ax.legend(fontsize=8); ax.set_title("Shuffled-label AUCs (100 runs)", fontsize=9)
fig.tight_layout(); fig.savefig("results/week6/fig_permutation_test.png", dpi=200)

json.dump(out, open("results/week6/summary.json", "w"), indent=2, default=float)
print("\ndone")
