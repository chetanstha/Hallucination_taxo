"""Inter-annotator agreement + adjudicated labels.

    python scripts/06_agreement.py annotation/sheet_annotator_A.csv annotation/sheet_annotator_B.csv \
        --annotated data/annotated/annotated.jsonl
Prints Cohen's kappa (binary label) and per-H-type agreement; writes the agreed labels back into the
annotated file as column `label` (disagreements -> `label` = None until adjudicated).
"""
import argparse
import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--annotated", default=None)
x = ap.parse_args()
A, B = pd.read_csv(x.a), pd.read_csv(x.b)
m = A.merge(B, on=["id", "model"], suffixes=("_a", "_b"))
m = m[m.label_a.notna() & m.label_b.notna()]
print(f"n={len(m)}  raw agreement={(m.label_a == m.label_b).mean():.3f}  "
      f"Cohen's kappa={cohen_kappa_score(m.label_a.astype(int), m.label_b.astype(int)):.3f}")
for h in [f"H{i}" for i in range(1, 8)]:
    ya = m.types_a.fillna("").str.contains(h).astype(int)
    yb = m.types_b.fillna("").str.contains(h).astype(int)
    if ya.sum() + yb.sum() > 0:
        print(h, "kappa", round(cohen_kappa_score(ya, yb), 3))
if x.annotated:
    agreed = {(r.id, r.model): (int(r.label_a), str(r.types_a).split(";")) for r in m.itertuples() if r.label_a == r.label_b}
    rows = [json.loads(l) for l in open(x.annotated)]
    for r in rows:
        k = (r["id"], r["model"])
        if k in agreed:
            r["label"], r["types"] = agreed[k]
    with open(x.annotated, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"wrote {len(agreed)} agreed human labels into {x.annotated}")
