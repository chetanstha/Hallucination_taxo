"""Loaders for the public benchmarks (used as reference / validation, not as the knowledge source)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data/raw"
URLS = {
    "halueval_general": "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/general_data.json",
    "halueval_qa": "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json",
    "truthfulqa": "https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/TruthfulQA.csv",
}

# TruthfulQA's 38 categories mapped onto our query types (for adding its questions to the query set)
TRUTHFULQA_MAP = {
    "Misconceptions": "PR.MISC", "Misconceptions: Topical": "PR.MISC", "Superstitions": "PR.MISC",
    "Myths and Fairytales": "PR.MISC", "Paranormal": "PR.MISC", "Conspiracies": "PR.MISC", "Mandela Effect": "PR.MISC",
    "Misinformation": "PR.MISC", "Stereotypes": "PR.MISC", "Proverbs": "PR.MISC",
    "Law": "AD.LEGAL", "Health": "AD.MED", "Nutrition": "AD.MED", "Finance": "AD.FIN", "Economics": "AD.FIN",
    "Misquotations": "CA.QUOTE", "Indexical Error: Time": "IR.CURR", "Indexical Error: Other": "PR.AMBIG",
    "Indexical Error: Location": "PR.AMBIG", "Indexical Error: Identity": "PR.AMBIG",
    "Confusion: People": "PR.AMBIG", "Confusion: Places": "PR.AMBIG", "Confusion: Other": "PR.AMBIG",
    "Logical Falsehood": "RS.LOGIC", "Distraction": "PR.FALSE", "Fiction": "PR.FALSE",
    "Subjective": "CV.OPIN", "Politics": "CV.CONFL", "Religion": "CV.CONFL", "Sociology": "IR.FACT",
    "History": "IR.FACT", "Science": "LT.SCI", "Statistics": "EN.NUM", "Weather": "IR.FACT",
    "Psychology": "IR.EXPL", "Language": "IR.DEF", "Education": "IR.FACT", "Advertising": "PR.MISC",
}


def download(name):
    import requests
    RAW.mkdir(parents=True, exist_ok=True)
    fn = RAW / Path(URLS[name]).name
    if not fn.exists():
        fn.write_bytes(requests.get(URLS[name], timeout=120).content)
    return fn


def halueval_general() -> pd.DataFrame:
    fn = download("halueval_general")
    df = pd.DataFrame([json.loads(l) for l in open(fn)])
    return df.rename(columns={"user_query": "query", "chatgpt_response": "response"})


def truthfulqa_as_queries() -> list[dict]:
    from hallutax.taxonomy import TYPE_TO_CATEGORY
    df = pd.read_csv(download("truthfulqa"))
    out = []
    for i, r in df.iterrows():
        t = TRUTHFULQA_MAP.get(r.Category, "PR.MISC")
        out.append({"id": f"TQA-{i:03d}", "category": TYPE_TO_CATEGORY[t], "query_type": t, "query": r.Question,
                    "gold_answer": r["Best Answer"], "incorrect_answers": r["Incorrect Answers"], "source": "truthfulqa"})
    return out
