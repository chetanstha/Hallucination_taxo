"""
Full-study analysis (E1-E6) on the annotated responses produced by detect.py
(and, ideally, human-reviewed labels in column `label`).

    python scripts/03_analyze_study.py --annotated data/annotated/annotated.jsonl --label-col label

E1  hallucination rate per category & query type  (Wilson CI, chi-square)
E2  H1-H7 type distribution per category            (cross-tab)
E3  cross-model comparison                          (rate per model x category)
E4  confidence vs correctness                       (reliability of verbal conf; over/under-confidence)
E5  risk prediction                                 (LR + Platt / isotonic, held-out test)
E6  ablation                                        (query / confidence / signals / combined)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hallutax.features import build_matrix                         # noqa: E402
from hallutax.metrics import chi2_independence, ece, prob_metrics, wilson_ci  # noqa: E402
from hallutax.risk_model import RiskModel                          # noqa: E402
from hallutax.taxonomy import CATEGORIES, QUERY_TYPES              # noqa: E402


def rates(df, keys):
    rows = []
    for k, g in df.groupby(keys):
        lo, hi = wilson_ci(int(g.y.sum()), len(g))
        rows.append({**dict(zip(keys if isinstance(keys, list) else [keys], k if isinstance(k, tuple) else [k])),
                     "n": len(g), "hallucinated": int(g.y.sum()), "rate": g.y.mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotated", default="data/annotated/annotated.jsonl")
    ap.add_argument("--label-col", default="auto_label", help="use 'label' once human-reviewed labels exist")
    ap.add_argument("--out", default="results/study")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([json.loads(l) for l in open(a.annotated)])
    df = df[df[a.label_col].notna()].copy()
    df["y"] = df[a.label_col].astype(int)
    summary = {"n_responses": len(df), "models": df.model.value_counts().to_dict(), "overall_rate": df.y.mean()}

    # E1
    rc = rates(df, ["category"]); rc["name"] = rc.category.map(lambda c: CATEGORIES[c].name)
    rt = rates(df, ["query_type"]); rt["name"] = rt.query_type.map(lambda t: QUERY_TYPES[t].name)
    rc.sort_values("rate", ascending=False).to_csv(out / "E1_rate_by_category.csv", index=False)
    rt.sort_values("rate", ascending=False).to_csv(out / "E1_rate_by_query_type.csv", index=False)
    summary["E1_chi2_category"] = chi2_independence(pd.crosstab(df.category, df.y).values)
    # E2
    types_col = "types" if "types" in df else "auto_types"
    ex = df[df.y == 1][["category", types_col]].explode(types_col).dropna()
    pd.crosstab(ex.category, ex[types_col]).to_csv(out / "E2_htype_by_category.csv")
    # E3
    rates(df, ["model", "category"]).to_csv(out / "E3_rate_by_model_category.csv", index=False)
    summary["E3_rate_by_model"] = df.groupby("model").y.mean().to_dict()
    # E4 confidence vs correctness
    if "conf_verbal" in df and df.conf_verbal.notna().any():
        d = df[df.conf_verbal.notna()]
        correct = 1 - d.y
        summary["E4"] = {"ece_verbal_conf": ece(correct.values, d.conf_verbal.values),
                         "mean_conf": d.conf_verbal.mean(), "accuracy": correct.mean(),
                         "overconfidence_rate": float(((d.conf_verbal >= 0.8) & (d.y == 1)).mean()),
                         "by_category": d.groupby("category").apply(
                             lambda g: pd.Series({"mean_conf": g.conf_verbal.mean(), "acc": 1 - g.y.mean()})).to_dict()}
    # E5/E6 - split by query id so the same query (answered by several models) never crosses splits
    df = df.reset_index(drop=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=0)
    tr, rest = next(gss.split(df, df.y, df["id"]))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=0)
    c_i, t_i = next(gss2.split(df.iloc[rest], df.y.iloc[rest], df["id"].iloc[rest]))
    cal, te = rest[c_i], rest[t_i]
    for c in ("conf_verbal", "conf_logprob_mean", "conf_self_consistency"):
        if c in df:
            df["sig_" + c] = df[c]
    res = {}
    for name, groups in [("query", ("query",)), ("response", ("response",)), ("signals", ("signals",)),
                         ("combined", ("query", "response", "signals"))]:
        X = build_matrix(df, groups)
        if X.shape[1] == 0:
            continue
        m = RiskModel().fit(X.iloc[tr], df.y.iloc[tr]).calibrate(X.iloc[cal], df.y.iloc[cal])
        res[name] = m.evaluate(X.iloc[te], df.y.iloc[te].values)
    summary["E5_E6"] = res
    json.dump(summary, open(out / "summary.json", "w"), indent=2, default=float)
    print(json.dumps(summary, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
