"""Landslide susceptibility modelling with spatial block cross-validation.

Workflow
  1. Balance the training sample (all landslide cells + an equal number of random non-landslide cells).
  2. Compare Logistic Regression, Random Forest and Gradient Boosting with
     SPATIAL BLOCK cross-validation (GroupKFold on grid blocks) so that neighbouring
     pixels never sit in both training and test folds. Random k-fold would inflate AUC.
  3. Fit the best model on all balanced samples, rank factor importance (permutation, on held-out blocks),
     predict probability for every cell and classify into five susceptibility classes (natural-breaks-free
     quantile classes).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FACTORS = ["elevation_m", "slope_deg", "rainfall_mm", "ndvi", "dist_road_m", "dist_stream_m", "lithology"]
SEED = 0


CATEGORICAL = ["lithology"]


def models():
    prep = ColumnTransformer([("num", StandardScaler(), [f for f in FACTORS if f not in CATEGORICAL]),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return {
        "Logistic regression": make_pipeline(prep, LogisticRegression(max_iter=2000)),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
        "Gradient boosting": GradientBoostingClassifier(random_state=SEED),
    }


def spatial_cv(model, X, y, groups, n_splits=5):
    aucs, oof = [], np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model.fit(X.iloc[tr], y[tr])
        p = model.predict_proba(X.iloc[te])[:, 1]
        oof[te] = p
        aucs.append(roc_auc_score(y[te], p))
    return np.array(aucs), oof


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=root / "data" / "demo_grid.csv")
    ap.add_argument("--outdir", default=root / "outputs")
    ap.add_argument("--block", type=int, default=20, help="spatial block size in cells")
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(exist_ok=True, parents=True)

    df = pd.read_csv(a.input)
    df["block"] = (df.row // a.block) * 1000 + (df.col // a.block)

    pos = df[df.landslide == 1]
    neg = df[df.landslide == 0].sample(len(pos), random_state=SEED)
    train = pd.concat([pos, neg]).reset_index(drop=True)
    X, y, groups = train[FACTORS], train.landslide.to_numpy(), train.block.to_numpy()

    results, oofs = {}, {}
    for name, m in models().items():
        aucs, oof = spatial_cv(m, X, y, groups)
        results[name] = {"auc_mean": round(float(aucs.mean()), 3), "auc_sd": round(float(aucs.std()), 3)}
        oofs[name] = oof
    best = max(results, key=lambda k: results[k]["auc_mean"])

    model = models()[best].fit(X, y)
    imp = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=15, random_state=SEED, n_jobs=-1)
    imp_df = pd.DataFrame({"factor": FACTORS, "importance": imp.importances_mean,
                           "sd": imp.importances_std}).sort_values("importance")

    df["susceptibility"] = model.predict_proba(df[FACTORS])[:, 1]
    df["class"] = pd.qcut(df.susceptibility, 5, labels=["Very low", "Low", "Moderate", "High", "Very high"])
    freq = df.groupby("class", observed=True).landslide.mean().round(4).to_dict()
    n = df.row.max() + 1
    smap = df.pivot(index="row", columns="col", values="susceptibility").to_numpy()
    lmap = df.pivot(index="row", columns="col", values="landslide").to_numpy()

    summary = {"n_training_samples": int(len(train)), "spatial_cv_auc": results, "best_model": best,
               "permutation_importance": imp_df.set_index("factor").importance.round(4).to_dict(),
               "landslide_frequency_by_class": {str(k): float(v) for k, v in freq.items()}}
    (out / "model_summary.json").write_text(json.dumps(summary, indent=2))
    df[["row", "col", "susceptibility", "class"]].to_csv(out / "susceptibility_scores.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    im = ax[0].imshow(smap, cmap="RdYlGn_r", origin="upper")
    r, c = np.where(lmap == 1)
    ax[0].scatter(c, r, s=1, c="k", alpha=0.35)
    ax[0].set_title(f"Susceptibility ({best})\n· = mapped landslide cells (synthetic data)")
    fig.colorbar(im, ax=ax[0], shrink=0.8, label="Probability")
    for name, oof in oofs.items():
        fpr, tpr, _ = roc_curve(y, oof)
        ax[1].plot(fpr, tpr, label=f"{name} (AUC {results[name]['auc_mean']:.2f})")
    ax[1].plot([0, 1], [0, 1], "k--", lw=0.7)
    ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title="Spatial-block CV ROC")
    ax[1].legend(frameon=False, fontsize=8)
    ax[2].barh(imp_df.factor, imp_df.importance, xerr=imp_df.sd, color="#2e86ab")
    ax[2].set(xlabel="Permutation importance (ΔAUC)", title="Factor importance")
    fig.savefig(out / "landslide_susceptibility.png", dpi=200)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
