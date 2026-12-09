"""
PILOT STUDY (real data, runs offline in ~1 min)

HaluEval "general" split = 4,507 real user queries answered by ChatGPT, each
response labelled by human annotators as hallucinated (yes/no).

Steps
  1. classify every query into our taxonomy (category -> query type)
  2. validate the classifier against 150 manually labelled queries
  3. E1/E3-style analysis: hallucination rate per category and per query type
     (Wilson 95% CI, chi-square test, Cramer's V)
  4. E5/E6: logistic-regression risk model with query-only / response-only /
     combined features, Platt vs isotonic calibration, held-out test set
  5. figures + results/*.csv + results/summary.json

    python scripts/02_halueval_category_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hallutax.classify import HybridClassifier, MLClassifier, RuleClassifier   # noqa: E402
from hallutax.features import build_matrix                                    # noqa: E402
from hallutax.metrics import (bootstrap_ci, chi2_independence, prob_metrics,   # noqa: E402
                              reliability_curve, wilson_ci)
from hallutax.risk_model import RiskModel                                      # noqa: E402
from hallutax.taxonomy import CATEGORIES, QUERY_TYPES                          # noqa: E402

RAW = ROOT / "data/raw/general_data.json"
GEN = ROOT / "data/queries/taxonomy_queries.jsonl"
MAN = ROOT / "data/annotations/manual_category_labels_150.json"
RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
SEED = 42


def load():
    rows = [json.loads(l) for l in open(RAW)]
    df = pd.DataFrame(rows).rename(columns={"user_query": "query", "chatgpt_response": "response"})
    df["y"] = (df["hallucination"] == "yes").astype(int)
    return df


def classify(df):
    ml = MLClassifier.from_jsonl(GEN)
    hyb = HybridClassifier(ml)
    preds = hyb.predict(df["query"].tolist())
    df["query_type"] = [p.query_type for p in preds]
    df["category"] = [p.category for p in preds]
    df["cls_method"] = [p.method for p in preds]
    # validation against manual labels
    man = json.load(open(MAN))["labels"]
    v = df[df["ID"].isin(man)].copy()
    v["gold"] = v["ID"].map(man)
    rule = RuleClassifier()
    rule_cat = [(rule.predict_one(q).category if rule.predict_one(q) else None) for q in v["query"]]
    ml_cat = [p.category for p in ml.predict(v["query"].tolist())]
    from sklearn.metrics import cohen_kappa_score
    val = {
        "n": int(len(v)),
        "hybrid_acc": float((v["category"] == v["gold"]).mean()),
        "hybrid_kappa": float(cohen_kappa_score(v["gold"], v["category"])),
        "ml_only_acc": float(np.mean([a == b for a, b in zip(ml_cat, v["gold"])])),
        "rule_coverage": float(np.mean([c is not None for c in rule_cat])),
        "rule_acc_when_fired": float(np.mean([a == b for a, b in zip(rule_cat, v["gold"]) if a is not None])),
    }
    v[["ID", "query", "gold", "category", "query_type", "cls_method"]].to_csv(RES / "classifier_validation_150.csv", index=False)
    return df, val


def rate_table(df, key, names):
    out = []
    for k, g in df.groupby(key):
        lo, hi = wilson_ci(int(g.y.sum()), len(g))
        out.append({key: k, "name": names[k].name, "n": len(g), "hallucinated": int(g.y.sum()),
                    "rate": g.y.mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(out).sort_values("rate", ascending=False)


def risk_models(df):
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, test_size=0.4, stratify=df.y, random_state=SEED)
    cal, te = train_test_split(rest, test_size=0.5, stratify=df.y.iloc[rest], random_state=SEED)
    out, models = {}, {}
    for name, groups in [("query_only", ("query",)), ("response_only", ("response",)), ("combined", ("query", "response"))]:
        X = build_matrix(df, groups)
        m = RiskModel(C=0.3).fit(X.iloc[tr], df.y.iloc[tr]).calibrate(X.iloc[cal], df.y.iloc[cal])
        ev = m.evaluate(X.iloc[te], df.y.iloc[te].values)
        p = m.predict(X.iloc[te], "platt")
        ev["auroc_ci95"] = bootstrap_ci(df.y.iloc[te].values, p, lambda a, b: prob_metrics(a, b)["auroc"], n=500)
        out[name], models[name] = ev, (m, X)
    base = df.y.iloc[tr].mean()
    out["base_rate_predictor"] = prob_metrics(df.y.iloc[te].values, np.full(len(te), base))
    out["split_sizes"] = {"train": len(tr), "calibration": len(cal), "test": len(te)}
    return out, models, te


# ------------------------------------------------------------------ figures
def fig_categories(ct, overall, path, min_n=30):
    ct = ct[ct.n >= min_n].sort_values("rate")
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    y = np.arange(len(ct))
    ax.barh(y, ct.rate * 100, color=BLUE, height=0.62)
    ax.errorbar(ct.rate * 100, y, xerr=[(ct.rate - ct.ci_low) * 100, (ct.ci_high - ct.rate) * 100],
                fmt="none", ecolor=INK, elinewidth=1, capsize=2.5)
    ax.axvline(overall * 100, color=ORANGE, lw=1.5, ls="--")
    ax.text(overall * 100 + 0.4, len(ct) - 0.4, f"overall {overall*100:.1f}%", color=INK, fontsize=8.5, va="center")
    ax.set_yticks(y, [f"{n}  (n={k})" for n, k in zip(ct.name, ct.n)], fontsize=8.5)
    for yi, r in zip(y, ct.rate):
        ax.text(1, yi, f"{r*100:.1f}%", va="center", ha="left", color="white", fontsize=8, fontweight="bold")
    ax.set_xlabel(f"Responses labelled hallucinated (%), 95% Wilson CI; categories with n ≥ {min_n}")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_types(tt, overall, path, min_n=40):
    tt = tt[tt.n >= min_n].sort_values("rate")
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=200)
    y = np.arange(len(tt))
    cols = [ORANGE if r > overall else BLUE for r in tt.rate]
    ax.barh(y, tt.rate * 100, color=cols, height=0.62)
    ax.errorbar(tt.rate * 100, y, xerr=[(tt.rate - tt.ci_low) * 100, (tt.ci_high - tt.rate) * 100],
                fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
    ax.axvline(overall * 100, color=INK2, lw=1, ls="--")
    ax.set_yticks(y, [f"{n} (n={k})" for n, k in zip(tt.name, tt.n)], fontsize=8)
    ax.set_xlabel(f"Hallucinated (%), 95% CI; types with n ≥ {min_n}. Orange = above overall")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_reliability(models, df, te, path, n_bins=8):
    """Equal-frequency bins so every point rests on ~n/8 test responses."""
    m, X = models["combined"]
    y = df.y.iloc[te].values
    fig, ax = plt.subplots(figsize=(4.6, 4.4), dpi=200)
    ax.plot([0, 0.6], [0, 0.6], color=INK2, lw=1, ls=":", label="perfect calibration")
    for meth, c, lab in [("none", ORANGE, "uncalibrated LR"), ("platt", BLUE, "Platt (sigmoid)"), ("isotonic", AQUA, "isotonic")]:
        p = m.predict(X.iloc[te], meth)
        q = pd.qcut(p, n_bins, labels=False, duplicates="drop")
        xs = [p[q == b].mean() for b in np.unique(q)]
        ys = [y[q == b].mean() for b in np.unique(q)]
        ax.plot(xs, ys, marker="o", ms=5, lw=2, color=c, label=lab)
    ax.set_xlabel("Mean predicted P(hallucination) per bin"); ax.set_ylabel("Observed hallucination rate")
    ax.set_xlim(0, 0.6); ax.set_ylim(0, 0.6); ax.grid(color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"Test set, n={len(te)}, {n_bins} equal-count bins", fontsize=9, color=INK2)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_ablation(res, path):
    names = ["query_only", "response_only", "combined"]
    labels = ["Query features\n(taxonomy)", "Response\nfeatures", "Combined"]
    au = [res[n]["platt"]["auroc"] for n in names]
    ci = [res[n]["auroc_ci95"] for n in names]
    fig, ax = plt.subplots(figsize=(4.6, 3.6), dpi=200)
    x = np.arange(3)
    for xi, a, c, col in zip(x, au, ci, [BLUE, AQUA, VIOLET]):
        ax.plot([xi, xi], c, color=col, lw=3, solid_capstyle="round")
        ax.plot(xi, a, "o", ms=10, color=col, mec="white", mew=2)
        ax.text(xi + 0.12, a, f"{a:.3f}", va="center", fontsize=9, color=INK)
    ax.axhline(0.5, color=INK2, lw=1, ls=":"); ax.text(2.45, 0.505, "chance", fontsize=8, color=INK2, ha="right")
    ax.set_xlim(-0.5, 2.6); ax.set_ylim(0.45, 0.78); ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylabel("Test AUROC (95% bootstrap CI)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    df = load()
    df, val = classify(df)
    overall = df.y.mean()
    ct = rate_table(df, "category", CATEGORIES)
    tt = rate_table(df, "query_type", QUERY_TYPES)
    ct.to_csv(RES / "halueval_rates_by_category.csv", index=False)
    tt.to_csv(RES / "halueval_rates_by_query_type.csv", index=False)
    df[["ID", "query", "category", "query_type", "cls_method", "y"]].to_csv(RES / "halueval_general_classified.csv", index=False)

    chi_cat = chi2_independence(pd.crosstab(df.category, df.y).values)
    big = tt[tt.n >= 40].query_type
    chi_type = chi2_independence(pd.crosstab(df[df.query_type.isin(big)].query_type, df[df.query_type.isin(big)].y).values)

    res, models, te = risk_models(df)
    coefs = models["combined"][0].coefficients()[:12]

    fig_categories(ct, overall, FIG / "fig1_rate_by_category.png")
    fig_types(tt, overall, FIG / "fig2_rate_by_query_type.png")
    fig_reliability(models, df, te, FIG / "fig3_reliability.png")
    fig_ablation(res, FIG / "fig4_ablation_auroc.png")

    summary = {
        "dataset": "HaluEval general (ChatGPT responses, human labels)",
        "n_queries": int(len(df)), "n_hallucinated": int(df.y.sum()), "overall_rate": float(overall),
        "overall_ci": wilson_ci(int(df.y.sum()), len(df)),
        "classifier_validation": val,
        "classified_by": df.cls_method.value_counts().to_dict(),
        "chi2_category": chi_cat, "chi2_query_type_n40": chi_type,
        "risk_model": res, "top_coefficients_combined": [(c, float(w)) for c, w in coefs],
    }
    json.dump(summary, open(RES / "summary.json", "w"), indent=2, default=float)
    # save artefacts for the API / dashboard
    import joblib
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"ml": MLClassifier.from_jsonl(GEN), "risk": models["combined"][0],
                 "category_rates": ct.set_index("category")[["rate", "n"]].to_dict("index"),
                 "type_rates": tt.set_index("query_type")[["rate", "n"]].to_dict("index"),
                 "overall_rate": float(overall)}, ROOT / "models/pilot_bundle.joblib")
    print(json.dumps({k: v for k, v in summary.items() if k != "risk_model"}, indent=1, default=float))
    for k in ("query_only", "response_only", "combined"):
        r = res[k]
        print(k, {m: {kk: round(vv, 4) for kk, vv in r[m].items()} for m in ("none", "platt", "isotonic")}, "AUROC CI", r["auroc_ci95"])
    print("base", res["base_rate_predictor"])
    print(ct.to_string(index=False))
    print(tt.to_string(index=False))


if __name__ == "__main__":
    main()
