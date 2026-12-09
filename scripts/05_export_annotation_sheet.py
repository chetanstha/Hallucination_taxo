"""Export a stratified sample (k per query type) to CSV for the two human annotators.

    python scripts/05_export_annotation_sheet.py --annotated data/annotated/annotated.jsonl --k 5
Produces annotation/sheet_annotator_A.csv and sheet_annotator_B.csv (same rows, blank label columns).
Fill: label (1 = hallucinated, 0 = not), types (e.g. "H1;H2"), notes.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--annotated", default="data/annotated/annotated.jsonl")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--out", default="annotation")
a = ap.parse_args()
df = pd.DataFrame([json.loads(l) for l in open(a.annotated)])
s = df.groupby("query_type", group_keys=False).apply(lambda g: g.sample(min(a.k, len(g)), random_state=0))
cols = ["id", "model", "category", "query_type", "query", "response", "gold_answer"]
sheet = s[cols].copy()
sheet["evidence_urls"] = s["evidence"].map(lambda ev: " | ".join(e["url"] for e in ev[:3]) if isinstance(ev, list) else "")
sheet["label"], sheet["types"], sheet["notes"] = "", "", ""
Path(a.out).mkdir(exist_ok=True)
for who in ("A", "B"):
    sheet.to_csv(f"{a.out}/sheet_annotator_{who}.csv", index=False)
print(f"{len(sheet)} rows -> {a.out}/sheet_annotator_[A|B].csv")
