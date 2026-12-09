"""
Poster figures + numbers from OUR OWN study data (the 4,800-query set answered by our LLMs).

    python scripts/04_study_figures.py --annotated data/annotated/annotated.jsonl [--label-col auto_label]

Writes figures/study/S1-S4 and results/study/poster_numbers.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hallutax.metrics import chi2_independence, ece, wilson_ci   # noqa: E402
from hallutax.taxonomy import CATEGORIES, HALLUCINATION_TYPES, QUERY_TYPES  # noqa: E402

BROWN, GOLD, TAN, DARKGOLD = "#492f24", "#d99a00", "#a07d68", "#8a6100"
MODEL_COLORS = [BROWN, GOLD, TAN, DARKGOLD]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def short(m):
    return m.split(":", 1)[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotated", default="data/annotated/annotated.jsonl")
    ap.add_argument("--label-col", default="auto_label")
    ap.add_argument("--fig-dir", default="figures/study")
    ap.add_argument("--res-dir", default="results/study")
    a = ap.parse_args()
    fig, res = Path(a.fig_dir), Path(a.res_dir)
    fig.mkdir(parents=True, exist_ok=True); res.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([json.loads(l) for l in open(a.annotated)])
    n_all = len(df)
    df = df[df[a.label_col].notna()].copy()
    df["y"] = df[a.label_col].astype(int)
    models = sorted(df.model.unique())
    overall = df.y.mean()
    nums = {"label_col": a.label_col, "n_responses": len(df), "n_unlabelled_dropped": n_all - len(df),
            "n_queries": int(df["id"].nunique()), "models": models, "overall_rate": overall,
            "overall_ci": wilson_ci(int(df.y.sum()), len(df)),
            "rate_by_model": {m: float(g.y.mean()) for m, g in df.groupby("model")},
            "chi2_category": chi2_independence(pd.crosstab(df.category, df.y).values)}

    # S1: category x model
    cat_order = df.groupby("category").y.mean().sort_values().index.tolist()
    fig1, ax = plt.subplots(figsize=(7.2, 0.42 * len(cat_order) * max(1, len(models) * 0.6) + 1.2), dpi=200)
    h = 0.8 / len(models)
    for i, m in enumerate(models):
        g = df[df.model == m].groupby("category").y
        r = g.mean().reindex(cat_order); k = g.sum().reindex(cat_order); n = g.count().reindex(cat_order)
        ci = [wilson_ci(int(kk), int(nn)) if nn > 0 else (np.nan, np.nan) for kk, nn in zip(k.fillna(0), n.fillna(0))]
        y = np.arange(len(cat_order)) + (i - (len(models) - 1) / 2) * h
        ax.barh(y, r * 100, height=h * 0.9, color=MODEL_COLORS[i % 4], label=short(m))
        ax.errorbar(r * 100, y, xerr=[[(rr - c[0]) * 100 for rr, c in zip(r, ci)], [(c[1] - rr) * 100 for rr, c in zip(r, ci)]],
                    fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5)
    ax.axvline(overall * 100, color=INK2, ls="--", lw=1)
    ax.set_yticks(np.arange(len(cat_order)), [CATEGORIES[c].name for c in cat_order], fontsize=8.5)
    ax.set_xlabel("Hallucinated responses (%), 95% Wilson CI")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    if len(models) > 1:
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig1.tight_layout(); fig1.savefig(fig / "S1_rate_by_category.png"); plt.close(fig1)

    rc = []
    for (m, c), g in df.groupby(["model", "category"]):
        lo, hi = wilson_ci(int(g.y.sum()), len(g))
        rc.append({"model": m, "category": c, "name": CATEGORIES[c].name, "n": len(g), "rate": g.y.mean(), "ci_low": lo, "ci_high": hi})
    pd.DataFrame(rc).to_csv(res / "S1_rate_by_model_category.csv", index=False)
    pooled = df.groupby("category").y.agg(["mean", "count"]).sort_values("mean", ascending=False)
    nums["highest_category"] = {"id": pooled.index[0], "name": CATEGORIES[pooled.index[0]].name, "rate": float(pooled["mean"].iloc[0])}
    nums["lowest_category"] = {"id": pooled.index[-1], "name": CATEGORIES[pooled.index[-1]].name, "rate": float(pooled["mean"].iloc[-1])}

    # S2: query types (pooled)
    t = df.groupby("query_type").y.agg(["mean", "sum", "count"]).sort_values("mean")
    fig2, ax = plt.subplots(figsize=(7.2, 0.19 * len(t) + 1.2), dpi=200)
    y = np.arange(len(t))
    ax.barh(y, t["mean"] * 100, color=[GOLD if v > overall else BROWN for v in t["mean"]], height=0.7)
    ax.axvline(overall * 100, color=INK2, ls="--", lw=1)
    ax.set_yticks(y, [f"{QUERY_TYPES[q].name} (n={n})" for q, n in zip(t.index, t["count"])], fontsize=6.5)
    ax.set_xlabel("Hallucinated (%), all models. Gold = above overall rate")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    fig2.tight_layout(); fig2.savefig(fig / "S2_rate_by_query_type.png"); plt.close(fig2)
    t.rename(columns={"mean": "rate", "sum": "hallucinated", "count": "n"}).to_csv(res / "S2_rate_by_query_type.csv")
    top = t.sort_values("mean", ascending=False).head(3)
    nums["top_query_types"] = [{"id": q, "name": QUERY_TYPES[q].name, "rate": float(r)} for q, r in top["mean"].items()]

    # S3: H1-H7 heat map
    types_col = "types" if "types" in df.columns and df["types"].notna().any() else "auto_types"
    ex = df[df.y == 1][["category", types_col]].explode(types_col).dropna()
    ex = ex[ex[types_col].isin(HALLUCINATION_TYPES)]
    if len(ex):
        ct = pd.crosstab(ex.category, ex[types_col]).reindex(columns=list(HALLUCINATION_TYPES), fill_value=0)
        share = ct.div(ct.sum(1), axis=0)
        fig3, ax = plt.subplots(figsize=(7.2, 0.38 * len(share) + 1.4), dpi=200)
        im = ax.imshow(share.values * 100, cmap="YlOrBr", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(7), [f"{k}\n{v[0].split()[0]}" for k, v in HALLUCINATION_TYPES.items()], fontsize=7.5)
        ax.set_yticks(range(len(share)), [CATEGORIES[c].name for c in share.index], fontsize=8)
        for i in range(share.shape[0]):
            for j in range(share.shape[1]):
                v = share.values[i, j] * 100
                if v >= 5:
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 55 else INK)
        fig3.colorbar(im, ax=ax, label="% of that category's hallucinations", shrink=0.8)
        ax.spines[:].set_visible(False)
        fig3.tight_layout(); fig3.savefig(fig / "S3_htype_by_category.png"); plt.close(fig3)
        ct.to_csv(res / "S3_htype_by_category.csv")
        nums["most_common_htype"] = ex[types_col].value_counts().index[0]

    # S4: confidence vs correctness
    if "conf_verbal" in df and df.conf_verbal.notna().sum() > 20:
        fig4, ax = plt.subplots(figsize=(4.6, 4.4), dpi=200)
        ax.plot([0, 1], [0, 1], color=INK2, ls=":", lw=1, label="perfect calibration")
        nums["E4"] = {}
        for i, (m, g) in enumerate(df[df.conf_verbal.notna()].groupby("model")):
            c, acc = g.conf_verbal.values, 1 - g.y.values
            bins = pd.qcut(c, min(8, len(np.unique(c))), labels=False, duplicates="drop")
            xs = [c[bins == b].mean() for b in np.unique(bins)]; ys = [acc[bins == b].mean() for b in np.unique(bins)]
            ax.plot(xs, ys, marker="o", lw=2, color=MODEL_COLORS[i % 4], label=short(m))
            nums["E4"][m] = {"mean_confidence": float(c.mean()), "accuracy": float(acc.mean()), "ece": ece(acc, c),
                             "overconfident_rate": float(((c >= 0.8) & (g.y.values == 1)).mean())}
        ax.set_xlabel("Model's stated confidence"); ax.set_ylabel("Fraction actually correct")
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.grid(color=GRID); ax.legend(frameon=False, fontsize=8)
        fig4.tight_layout(); fig4.savefig(fig / "S4_confidence_vs_correct.png"); plt.close(fig4)

    json.dump(nums, open(res / "poster_numbers.json", "w"), indent=2, default=float)
    print(json.dumps(nums, indent=1, default=float))


if __name__ == "__main__":
    main()
