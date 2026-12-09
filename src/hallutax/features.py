"""
Feature extraction for the hallucination-risk model (logistic regression).

Feature groups (for the E6 ablation):
  query     - taxonomy category / query type one-hot + query surface features
  response  - observable properties of the model answer (length, numbers,
              named entities, hedging, list format, URLs ...)
  signals   - verification / confidence signals when available
              (s_sim, P_sup, P_con, P_neu, judge verdict, verbalized conf,
              token log-prob, self-consistency). These come from the full
              pipeline (detect.py); they are absent in the HaluEval pilot.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from hallutax.taxonomy import CATEGORIES, QUERY_TYPES

HEDGES = r"\b(may|might|could|possibly|perhaps|likely|unlikely|approximately|about|around|roughly|i think|i believe|it is possible|not sure|unclear|estimated?)\b"
REFUSAL = r"\b(i('m| am) (sorry|unable|not able)|as an ai|i cannot|i can't|i do not have access|i don't have access|no information)\b"
NUM = r"\b\d[\d,\.]*\b"
CAPWORD = r"(?<![\.\!\?]\s)(?<!^)\b[A-Z][a-z]{2,}\b"
URL = r"https?://|www\."


def query_surface(q: str) -> dict:
    return {
        "q_len_log": np.log1p(len(q.split())),
        "q_has_input": float(bool(re.search(r"(:\s|\n|\"|“|input|given|following)", q, re.I))),
        "q_has_url": float(bool(re.search(URL, q))),
        "q_asks_current": float(bool(re.search(r"\b(current|latest|recent|today|now|news)\b", q, re.I))),
        "q_asks_number": float(bool(re.search(r"\b(how many|how much|number of|percentage|statistic|population|price)\b", q, re.I))),
        "q_asks_list": float(bool(re.search(r"\b(list|name \d|five|ten|three|examples)\b", q, re.I))),
    }


def response_surface(r: str) -> dict:
    words = r.split()
    n = max(1, len(words))
    return {
        "r_len_log": np.log1p(len(words)),
        "r_num_density": len(re.findall(NUM, r)) / n,
        "r_cap_density": len(re.findall(CAPWORD, r)) / n,
        "r_hedge": float(bool(re.search(HEDGES, r, re.I))),
        "r_refusal": float(bool(re.search(REFUSAL, r, re.I))),
        "r_has_url": float(bool(re.search(URL, r))),
        "r_list_format": float(bool(re.search(r"(^|\n)\s*(\d+[\.\)]|[-•*])\s", r))),
        "r_has_year": float(bool(re.search(r"\b(1[5-9]\d\d|20\d\d)\b", r))),
        "r_quote": float(bool(re.search(r"[\"“].{10,}[\"”]", r))),
    }


def build_matrix(df: pd.DataFrame, groups=("query", "response")) -> pd.DataFrame:
    parts = []
    if "query" in groups:
        cat = pd.get_dummies(pd.Categorical(df["category"], categories=list(CATEGORIES)), prefix="cat")
        typ = pd.get_dummies(pd.Categorical(df["query_type"], categories=list(QUERY_TYPES)), prefix="type")
        qs = pd.DataFrame([query_surface(q) for q in df["query"]])
        parts += [cat, typ, qs]
    if "response" in groups:
        parts.append(pd.DataFrame([response_surface(r) for r in df["response"]]))
    if "signals" in groups:
        sig_cols = [c for c in df.columns if c.startswith("sig_")]
        parts.append(df[sig_cols].reset_index(drop=True).fillna(0.0))
    X = pd.concat([p.reset_index(drop=True) for p in parts], axis=1).astype(float)
    return X
