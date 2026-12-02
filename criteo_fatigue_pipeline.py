"""
Explainable ML for Advertising Campaign Fatigue Prediction
Reproducible pipeline for the Criteo Attribution Modeling for Bidding dataset.

Team: Aditi Grover, Pooja Singh, Shardul Datir (Goa Institute of Management)

Usage
-----
    python criteo_fatigue_pipeline.py --data criteo_attribution_dataset.tsv.gz \
        --out results --user-sample 0.03 --seed 42

Every number reported in the final report is written by this script to the
`results/` folder (CSV + PNG). Nothing in the report should be typed by hand.

Design decisions frozen BEFORE any model is fitted (see report, Section III):
  * Label     : conversion within LABEL_WINDOW_DAYS (default 7) of the impression.
  * Split     : temporal, by impression day
                train = days [0, 14), validation = [14, 18), test = [18, 23).
                Days 23-30 are used only to observe whether late impressions
                converted (label-maturity buffer), never for training/testing.
  * Features  : computed only from information available at impression time.
  * Excluded  : conversion_timestamp, conversion_id, attribution, click_pos,
                click_nb, cpo, and the current impression's own click flag.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             log_loss, precision_score, recall_score, f1_score)

DAY = 86400
COLS = ["timestamp", "uid", "campaign", "conversion", "conversion_timestamp",
        "conversion_id", "attribution", "click", "click_pos", "click_nb", "cost",
        "cpo", "time_since_last_click"] + [f"cat{i}" for i in range(1, 10)]
LEAKY = ["conversion_timestamp", "conversion_id", "attribution", "click_pos",
         "click_nb", "cpo"]


# --------------------------------------------------------------------------- 1. load
def keep_user(uid, user_sample, seed):
    """Deterministic pseudo-random user sample: same users every run for a given seed."""
    h = (uid.astype(np.uint64) * np.uint64(2654435761) + np.uint64(seed)) % np.uint64(2**32)
    return (h.astype(np.float64) / 2**32) < user_sample


def load(path, user_sample, seed, chunksize=1_000_000):
    """Read the file in chunks (memory-safe on Colab) and keep whole USERS only,
    so every sampled user's exposure history stays complete."""
    parts, n_total = [], 0
    for chunk in pd.read_csv(path, sep="\t", compression="infer", chunksize=chunksize):
        chunk.columns = [c.strip() for c in chunk.columns]
        missing = [c for c in COLS if c not in chunk.columns]
        if missing:
            raise ValueError(f"Missing expected columns: {missing}")
        n_total += len(chunk)
        if user_sample < 1.0:
            chunk = chunk[keep_user(chunk["uid"].values, user_sample, seed)]
        for c in chunk.columns:  # shrink memory: 64-bit -> smallest safe type
            if chunk[c].dtype.kind == "i":
                chunk[c] = pd.to_numeric(chunk[c], downcast="integer")
            elif chunk[c].dtype.kind == "f":
                chunk[c] = chunk[c].astype(np.float32)
        parts.append(chunk)
        print(f"  read {n_total:,} rows, kept {sum(len(p) for p in parts):,}", flush=True)
    df = pd.concat(parts, ignore_index=True)
    for c in ["timestamp", "conversion_timestamp", "uid", "campaign", "conversion_id"]:
        df[c] = df[c].astype(np.int64)  # keep IDs/times exact for arithmetic
    return df


# --------------------------------------------------------------------------- 2. audit
def audit(df, window_days):
    a = {
        "impressions": int(len(df)),
        "unique_users": int(df["uid"].nunique()),
        "unique_campaigns": int(df["campaign"].nunique()),
        "user_campaign_pairs": int(df.groupby(["uid", "campaign"]).ngroups),
        "impressions_with_conversion_flag": int(df["conversion"].sum()),
        "impression_level_conversion_rate": float(df["conversion"].mean()),
        "unique_conversion_events": int(df.loc[df["conversion_id"] != -1, "conversion_id"].nunique()),
        "clicked_impressions": int(df["click"].sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "days_covered": float((df["timestamp"].max() - df["timestamp"].min()) / DAY),
        "label_window_days": window_days,
    }
    a["missing_values"] = {c: int(v) for c, v in df.isna().sum().items() if v > 0}
    return a


# --------------------------------------------------------------------------- 3. label + features
def build(df, window_days):
    df = df.sort_values(["uid", "campaign", "timestamp"]).copy()
    lag = df["conversion_timestamp"] - df["timestamp"]
    df["y"] = ((df["conversion"] == 1) & (lag >= 0) & (lag <= window_days * DAY)).astype(int)

    g = df.groupby(["uid", "campaign"], sort=False)
    df["freq"] = g.cumcount() + 1                                   # this is the k-th exposure
    df["past_clicks"] = g["click"].cumsum() - df["click"]           # clicks BEFORE this impression
    df["clicked_before"] = (df["past_clicks"] > 0).astype(int)
    df["hours_since_prev_imp"] = g["timestamp"].diff().fillna(-DAY) / 3600.0
    df["first_exposure"] = (df["freq"] == 1).astype(int)

    gu = df.sort_values(["uid", "timestamp"]).groupby("uid", sort=False)
    df["user_total_exposures_so_far"] = gu.cumcount() + 1
    df["user_campaigns_seen_so_far"] = (
        df.sort_values(["uid", "timestamp"])
          .assign(new=lambda d: ~d.duplicated(["uid", "campaign"]))
          .groupby("uid")["new"].cumsum())

    tslc = df["time_since_last_click"]
    df["no_prior_click_signal"] = (tslc < 0).astype(int)
    df["hours_since_last_click"] = np.where(tslc < 0, -1, tslc / 3600.0)
    df["day"] = (df["timestamp"] // DAY).astype(int)
    df = df.drop(columns=LEAKY)
    return df.sort_values("timestamp").reset_index(drop=True)


def freq_bucket(f):
    return pd.cut(f, [0, 1, 3, 5, np.inf], labels=["1", "2-3", "4-5", "6+"])


NUM = ["freq", "past_clicks", "clicked_before", "hours_since_prev_imp", "first_exposure",
       "user_total_exposures_so_far", "user_campaigns_seen_so_far", "no_prior_click_signal",
       "hours_since_last_click", "cost"]
CAT = ["campaign"] + [f"cat{i}" for i in range(1, 10)]


def encode(train, others):
    """Frequency-encode high-cardinality categoricals using TRAIN data only."""
    maps = {c: train[c].value_counts(normalize=True) for c in CAT}
    out = []
    for d in [train] + others:
        X = d[NUM].copy()
        for c in CAT:
            X[c + "_freq_enc"] = d[c].map(maps[c]).fillna(0.0)
        out.append(X)
    return out


# --------------------------------------------------------------------------- 4. split (frozen)
def split(df, tr_end, va_end, te_end):
    tr = df[df["day"] < tr_end]
    va = df[(df["day"] >= tr_end) & (df["day"] < va_end)]
    te = df[(df["day"] >= va_end) & (df["day"] < te_end)]
    return tr, va, te


# --------------------------------------------------------------------------- 5. models
def models(pos_weight, seed):
    m = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=50,
                                                n_jobs=-1, random_state=seed),
    }
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                                     subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                                     n_jobs=-1, random_state=seed)
    except ImportError:
        m["Gradient Boosting (sklearn, XGBoost not installed)"] = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, random_state=seed)
    try:
        from lightgbm import LGBMClassifier
        m["LightGBM"] = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63,
                                       subsample=0.8, colsample_bytree=0.8, random_state=seed,
                                       verbose=-1)
    except ImportError:
        pass
    return m


def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p), "LogLoss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
            "Precision": precision_score(y, yhat, zero_division=0),
            "Recall": recall_score(y, yhat, zero_division=0),
            "F1": f1_score(y, yhat, zero_division=0), "Threshold": thr}


def best_threshold(y, p):
    grid = np.unique(np.quantile(p, np.linspace(0.5, 0.995, 100)))
    return float(max(grid, key=lambda t: f1_score(y, (p >= t).astype(int), zero_division=0)))


def bootstrap_ci(y, p, users, fn, n=200, seed=0):
    """Cluster bootstrap by USER so repeated impressions of one user are resampled together."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(users)
    idx_by_user = pd.Series(np.arange(len(users))).groupby(users).apply(np.array)
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate(idx_by_user.loc[pick].values)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(fn(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# --------------------------------------------------------------------------- 6. main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--user-sample", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--label-window-days", type=int, default=7)
    ap.add_argument("--train-end-day", type=int, default=14)
    ap.add_argument("--valid-end-day", type=int, default=18)
    ap.add_argument("--test-end-day", type=int, default=23)
    ap.add_argument("--min-support", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    np.random.seed(a.seed)

    raw = load(a.data, a.user_sample, a.seed)
    au = audit(raw, a.label_window_days)
    df = build(raw, a.label_window_days)
    tr, va, te = split(df, a.train_end_day, a.valid_end_day, a.test_end_day)
    au["split"] = {n: {"impressions": int(len(d)), "users": int(d["uid"].nunique()),
                       "positives": int(d["y"].sum()), "positive_rate": float(d["y"].mean())}
                   for n, d in [("train", tr), ("validation", va), ("test", te)]}
    au["test_users_also_in_train_share"] = float(te["uid"].isin(set(tr["uid"])).mean())
    json.dump(au, open(f"{a.out}/01_data_audit.json", "w"), indent=2)
    print(json.dumps(au, indent=2))

    Xtr, Xva, Xte = encode(tr, [va, te])
    ytr, yva, yte = tr["y"].values, va["y"].values, te["y"].values

    # Benchmark: training conversion rate per frequency bucket
    rate = tr.groupby(freq_bucket(tr["freq"]), observed=False)["y"].mean()
    bench = lambda d: freq_bucket(d["freq"]).map(rate).astype(float).fillna(ytr.mean()).values

    rows, fitted, preds = [], {}, {}
    validation_rows = []

    # Frequency benchmark
    pva, pte = bench(va), bench(te)
    thr = best_threshold(yva, pva)

    validation_rows.append({
        "Model": "Frequency-bucket benchmark",
        **metrics(yva, pva, thr)
    })
    rows.append({
        "Model": "Frequency-bucket benchmark",
        **metrics(yte, pte, thr)
    })
    preds["Frequency-bucket benchmark"] = pte

    # Train and evaluate machine-learning models
    for name, m in models(ytr.mean(), a.seed).items():
        m.fit(Xtr, ytr)

        pva = m.predict_proba(Xva)[:, 1]
        pte = m.predict_proba(Xte)[:, 1]

        # Threshold is selected using validation data only
        thr = best_threshold(yva, pva)

        # Store validation performance for model selection
        validation_rows.append({
            "Model": name,
            **metrics(yva, pva, thr)
        })

        # Store test performance for final evaluation
        rows.append({
            "Model": name,
            **metrics(yte, pte, thr)
        })

        fitted[name] = m
        preds[name] = pte

        print("fitted", name)

    # Select the best model using VALIDATION PR-AUC
    val_res = pd.DataFrame(validation_rows)
    val_res.round(4).to_csv(
        f"{a.out}/02_model_comparison_validation.csv",
        index=False
    )

    # Test results are reported separately
    res = pd.DataFrame(rows)
    users = te["uid"].values

    for col, fn in [
        ("ROC-AUC", roc_auc_score),
        ("PR-AUC", average_precision_score)
    ]:
        cis = [
            bootstrap_ci(yte, preds[m], users, fn, seed=a.seed)
            for m in res["Model"]
        ]
        res[col + " 95% CI"] = [
            f"[{lo:.3f}, {hi:.3f}]" for lo, hi in cis
        ]

    res.round(4).to_csv(
        f"{a.out}/02_model_comparison_test.csv",
        index=False
    )

    print("\\nVALIDATION RESULTS:")
    print(val_res.round(4).to_string())

    print("\\nFINAL TEST RESULTS:")
    print(res.round(4).to_string())

    best = (
        val_res.iloc[1:]
        .sort_values("PR-AUC", ascending=False)["Model"]
        .iloc[0]
    )
    bm = fitted[best]

    print("\\nBest model selected using validation data:", best)


    # Save model and processed data for later analysis and dashboard
    import joblib

    joblib.dump(
        {
            "model": bm,
            "model_name": best,
            "feature_columns": list(Xtr.columns),
            "seed": a.seed
        },
        f"{a.out}/07_selected_model.joblib"
    )

    # Save complete processed sample
    joblib.dump(df, f"{a.out}/07_processed_sample.joblib", compress=3)

    # Save training data and identifiers
    train_export = Xtr.copy()
    train_export["y"] = ytr
    train_export["uid"] = tr["uid"].values
    train_export["campaign"] = tr["campaign"].values
    train_export["day"] = tr["day"].values
    train_export.to_csv(f"{a.out}/08_train_features.csv", index=False)

    # Save validation data and identifiers
    validation_export = Xva.copy()
    validation_export["y"] = yva
    validation_export["uid"] = va["uid"].values
    validation_export["campaign"] = va["campaign"].values
    validation_export["day"] = va["day"].values
    validation_export.to_csv(f"{a.out}/09_validation_features.csv", index=False)

    # Save test data and identifiers
    test_export = Xte.copy()
    test_export["y"] = yte
    test_export["uid"] = te["uid"].values
    test_export["campaign"] = te["campaign"].values
    test_export["day"] = te["day"].values
    test_export.to_csv(f"{a.out}/10_test_features.csv", index=False)

    print("Saved model, processed sample and all three data splits.")


    # Calibration table (10 bins of predicted probability)
    cal = pd.DataFrame({"p": preds[best], "y": yte})
    cal["bin"] = pd.qcut(cal["p"], 10, duplicates="drop")
    cal.groupby("bin", observed=True).agg(n=("y", "size"), mean_predicted=("p", "mean"),
                                          observed_rate=("y", "mean")).reset_index() \
       .to_csv(f"{a.out}/03_calibration_{best.replace(' ', '_')}.csv", index=False)

    # Observed conversion rate by exposure frequency (descriptive, with support + Wilson CI)
    obs = te.assign(f=te["freq"].clip(upper=15)).groupby("f")["y"].agg(["sum", "size"])
    obs["rate"] = obs["sum"] / obs["size"]
    obs[["ci_low", "ci_high"]] = [wilson(k, n) for k, n in zip(obs["sum"], obs["size"])]
    obs["supported"] = obs["size"] >= a.min_support
    obs.rename(columns={"sum": "conversions", "size": "impressions"}).to_csv(
        f"{a.out}/04_observed_rate_by_frequency.csv")

    # Simulated frequency response (association, NOT causal effect)
    fmax = int(obs.index[obs["supported"]].max()) if obs["supported"].any() else 5
    base = te.sample(min(20000, len(te)), random_state=a.seed)
    sim = []
    rng = np.random.default_rng(a.seed)
    for f in range(1, fmax + 1):
        d = base.copy()
        d["freq"] = f
        d["first_exposure"] = int(f == 1)
        d["past_clicks"] = np.minimum(d["past_clicks"], f - 1)   # keep history internally consistent
        d["clicked_before"] = (d["past_clicks"] > 0).astype(int)
        p = bm.predict_proba(encode(tr, [d])[1])[:, 1]
        boots = [p[rng.integers(0, len(p), len(p))].mean() for _ in range(200)]
        sim.append({"frequency": f, "mean_predicted_conversion": p.mean(),
                    "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5),
                    "observed_support_in_test": int(obs.loc[f, "size"]) if f in obs.index else 0})
    sim = pd.DataFrame(sim)
    sim["marginal_change_pp"] = sim["mean_predicted_conversion"].diff() * 100
    sim.to_csv(f"{a.out}/05_simulated_frequency_response.csv", index=False)

    plt.figure(figsize=(6, 3.6))
    plt.plot(sim["frequency"], sim["mean_predicted_conversion"] * 100, "o-", label=f"Simulated ({best})")
    plt.fill_between(sim["frequency"], sim["ci_low"] * 100, sim["ci_high"] * 100, alpha=0.2)
    o = obs.loc[obs.index <= fmax]
    plt.plot(o.index, o["rate"] * 100, "s--", label="Observed rate (test)")
    plt.xlabel("Exposure number within user-campaign"); plt.ylabel("Conversion probability (%)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"{a.out}/05_frequency_response.png", dpi=200)

    # Explainability: SHAP if installed, otherwise permutation importance
    Xs = Xte.sample(min(5000, len(Xte)), random_state=a.seed)
    try:
        import shap
        model_for_shap = bm[-1] if hasattr(bm, "steps") else bm
        ex = shap.TreeExplainer(model_for_shap) if not hasattr(bm, "steps") else shap.LinearExplainer(
            model_for_shap, bm[0].transform(Xs))
        sv = ex.shap_values(Xs if not hasattr(bm, "steps") else bm[0].transform(Xs))
        sv = sv[1] if isinstance(sv, list) else sv
        sv = sv[..., 1] if sv.ndim == 3 else sv
        imp = pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False)
        method = "mean_abs_shap"
        plt.figure(); shap.summary_plot(sv, Xs, show=False, max_display=12)
        plt.tight_layout(); plt.savefig(f"{a.out}/06_shap_summary.png", dpi=200)
    except ImportError:
        from sklearn.inspection import permutation_importance
        r = permutation_importance(bm, Xs, te.loc[Xs.index, "y"].values, scoring="average_precision",
                                   n_repeats=5, random_state=a.seed)
        imp = pd.Series(r.importances_mean, index=Xs.columns).sort_values(ascending=False)
        method = "permutation_importance_pr_auc (shap not installed)"
    imp.rename(method).to_csv(f"{a.out}/06_feature_importance.csv")
    print("Best model:", best, "\nTop features:\n", imp.head(10))


if __name__ == "__main__":
    main()
