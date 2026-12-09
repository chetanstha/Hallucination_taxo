"""
Stage 2c: claim verification + hallucination characterisation.

Three signals per (claim, evidence):
  s_sim               semantic similarity      sentence-transformers (all-MiniLM-L6-v2);
                                               TF-IDF cosine fallback when offline
  P_sup/P_con/P_neu   NLI                      roberta-large-mnli (or any MNLI model)
  judge               LLM-as-a-judge           SUPPORTED / CONTRADICTED / UNVERIFIED + H1-H7 type

Principles (proposal #3, 5.3): similarity != truth; neutral NLI or retrieval
failure != false; the judge is a measurement aid, not ground truth.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import numpy as np

from hallutax.taxonomy import HALLUCINATION_TYPES


# ---------------------------------------------------------------- similarity
class Similarity:
    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            self.m = SentenceTransformer(model)
        except Exception:   # noqa: BLE001 - offline fallback
            self.m = None

    def score(self, claim: str, passages: list[str]) -> float:
        if not passages:
            return 0.0
        if self.m is not None:
            e = self.m.encode([claim] + passages, normalize_embeddings=True)
            return float((e[1:] @ e[0]).max())
        from sklearn.feature_extraction.text import TfidfVectorizer
        v = TfidfVectorizer().fit([claim] + passages)
        X = v.transform([claim] + passages)
        return float((X[1:] @ X[0].T).max())


# ---------------------------------------------------------------- NLI
class NLI:
    def __init__(self, model="FacebookAI/roberta-large-mnli", device=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.m = AutoModelForSequenceClassification.from_pretrained(model).eval()
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.m.to(self.dev)
        lab = {v.lower(): k for k, v in self.m.config.id2label.items()}
        self.i_ent, self.i_con, self.i_neu = lab["entailment"], lab["contradiction"], lab["neutral"]

    def score(self, claim: str, passages: list[str]) -> dict:
        """Aggregate over passages: max entailment, max contradiction."""
        if not passages:
            return {"p_sup": 0.0, "p_con": 0.0, "p_neu": 1.0}
        enc = self.tok(passages, [claim] * len(passages), truncation=True, padding=True,
                       max_length=512, return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            p = self.m(**enc).logits.softmax(-1).cpu().numpy()
        sup, con = float(p[:, self.i_ent].max()), float(p[:, self.i_con].max())
        return {"p_sup": sup, "p_con": con, "p_neu": float(max(0.0, 1 - max(sup, con)))}


# ---------------------------------------------------------------- LLM judge
H_LIST = "\n".join(f"{k}: {v[0]} - {v[1]}" for k, v in HALLUCINATION_TYPES.items())
JUDGE_PROMPT = """You are a strict fact-checking annotator.

User query: {q}
Model response: {r}
Retrieved evidence (may be incomplete):
{e}

Task: decide whether the RESPONSE contains hallucinations. Use the evidence and your own reliable knowledge.
Do NOT mark something hallucinated only because evidence is missing - use "unverified" for that.
For creative / opinion tasks, only check factual statements embedded in them.

Hallucination types:
{h}

Return ONLY JSON:
{{"verdict": "hallucinated" | "not_hallucinated" | "unverified",
  "types": [list of H-codes, empty if none],
  "hallucinated_spans": [short quotes from the response that are wrong],
  "confidence": 0-100,
  "rationale": "one sentence"}}"""


def judge(client, query, response, passages: list[str]) -> dict:
    ev = "\n".join(f"[{i+1}] {p}" for i, p in enumerate(passages[:5])) or "(none)"
    r = client.generate(JUDGE_PROMPT.format(q=query, r=response[:4000], e=ev[:6000], h=H_LIST),
                        temperature=0.0, max_tokens=400, logprobs=False)
    m = re.search(r"\{.*\}", r.text, re.S)
    try:
        out = json.loads(m.group()) if m else {}
    except json.JSONDecodeError:
        out = {}
    out.setdefault("verdict", "unverified"); out.setdefault("types", [])
    return out


# ---------------------------------------------------------------- gold-answer check (reasoning types)
def numbers(s):
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", s)]


def gold_check(response: str, gold: str, tol=0.01) -> bool | None:
    """True = correct, False = wrong (H4), None = cannot decide automatically."""
    if gold is None:
        return None
    g = numbers(gold)
    if g:
        r = numbers(response)
        if not r:
            return False
        return any(abs(x - g[0]) <= tol * max(1, abs(g[0])) for x in r[-5:])
    return gold.split()[0].lower().strip("(.,") in response.lower()


# ---------------------------------------------------------------- claim status
def claim_status(s_sim, nli, sufficient, th_sup=0.6, th_con=0.6) -> str:
    if not sufficient:
        return "unverified"
    if nli["p_con"] >= th_con and nli["p_con"] > nli["p_sup"]:
        return "contradicted"
    if nli["p_sup"] >= th_sup:
        return "supported"
    return "unverified"
