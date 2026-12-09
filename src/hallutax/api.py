"""
FastAPI prototype + built-in dashboard.

    uvicorn hallutax.api:app --reload --app-dir src      ->  http://127.0.0.1:8000

Endpoints
  GET  /                       dashboard (taxonomy, pilot results, live analyser)
  GET  /taxonomy               the 3-tier taxonomy + H1-H7
  GET  /results                pilot results (category / type rates, risk-model metrics)
  GET  /study                  our own run (results/study/*, LLM-judge labels) + unverified counts
  POST /classify   {query}     -> category, query type, historical hallucination rate
  POST /ask        {query, judge?: bool}
                               -> gets the answer from gpt-4o-mini (same prompt as the study), its stated
                                  confidence, the /analyze result, and (judge=true) a gpt-4o judge verdict
  POST /analyze    {query, response, verify?: bool}
                               -> category/type, claims, P(hallucination) from the calibrated
                                  risk model, and (verify=true + models installed) evidence + NLI
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from hallutax.claims import is_checkable, rule_based_claims
from hallutax.classify import HybridClassifier
from hallutax.features import build_matrix
from hallutax.taxonomy import CATEGORIES, HALLUCINATION_TYPES, QUERY_TYPES, TAXONOMY

ROOT = Path(__file__).resolve().parents[2]
STUDY_RES = ROOT / "results/study"
STUDY_ANN = ROOT / "data/annotated/annotated_judge_only.jsonl"   # labels behind results/study (see CLAUDE.md)
STUDY_SETUP = ("LLM-judge labels, not human labels: 1,200 queries (25 per query type) answered by gpt-4o-mini "
               "and labelled by a gpt-4o judge without external evidence. Responses the judge marked "
               "'unverified' have no label and are excluded from every rate.")
app = FastAPI(title="Query-Based Hallucination Taxonomy API", version="1.0")
if (ROOT / "figures").exists():
    app.mount("/figures", StaticFiles(directory=ROOT / "figures"), name="figures")
app.mount("/assets", StaticFiles(directory=Path(__file__).parent / "assets"), name="assets")   # UW logos


@lru_cache
def bundle():
    b = joblib.load(ROOT / "models/pilot_bundle.joblib")
    b["hybrid"] = HybridClassifier(b["ml"])
    return b


ASK_MODEL, JUDGE_MODEL = "openai:gpt-4o-mini", "openai:gpt-4o"   # same pair as the study; judge is stronger


def _ensure_openai_key() -> bool:
    """Use OPENAI_API_KEY from the environment, else read it from ROOT/.env. The key is never returned or logged."""
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return True
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "OPENAI_API_KEY" and v.strip().strip("\"'"):
                os.environ["OPENAI_API_KEY"] = v.strip().strip("\"'")
                return True
    return False


def _safe_err(e: Exception) -> str:
    return re.sub(r"sk-[A-Za-z0-9_-]+", "<key>", str(e))[:300]


class Q(BaseModel):
    query: str


class Ask(BaseModel):
    query: str
    judge: bool = False
    verify: bool = False


class QR(BaseModel):
    query: str
    response: str
    verify: bool = False


def _classify(q):
    b = bundle()
    p = b["hybrid"].predict([q])[0]
    return {"category": p.category, "category_name": CATEGORIES[p.category].name,
            "query_type": p.query_type, "query_type_name": QUERY_TYPES[p.query_type].name,
            "method": p.method, "classifier_confidence": round(p.confidence, 3),
            "historical_rate_category": b["category_rates"].get(p.category),
            "historical_rate_type": b["type_rates"].get(p.query_type)}


@app.get("/taxonomy")
def taxonomy():
    return {"categories": [{"id": c.id, "name": c.name, "description": c.description,
                            "types": [t.__dict__ for t in c.types]} for c in TAXONOMY],
            "hallucination_types": HALLUCINATION_TYPES}


@app.get("/results")
def results():
    s = json.load(open(ROOT / "results/summary.json"))
    s["by_category"] = pd.read_csv(ROOT / "results/halueval_rates_by_category.csv").to_dict("records")
    s["by_query_type"] = pd.read_csv(ROOT / "results/halueval_rates_by_query_type.csv").to_dict("records")
    return s


@app.get("/study")
def study():
    """Our own run. Every number is read from files written by scripts 03/04 (no hard-coded values)."""
    if not (STUDY_RES / "poster_numbers.json").exists():
        return {"available": False}
    out = {"available": True, "setup": STUDY_SETUP, "numbers": json.load(open(STUDY_RES / "poster_numbers.json")),
           "by_category": pd.read_csv(STUDY_RES / "E1_rate_by_category.csv").to_dict("records"),
           "by_query_type": pd.read_csv(STUDY_RES / "E1_rate_by_query_type.csv").to_dict("records"),
           "figures": sorted(f.name for f in (ROOT / "figures/study").glob("S*.png"))}
    if STUDY_ANN.exists():
        ann = pd.DataFrame([json.loads(l) for l in open(STUDY_ANN)])
        unv = ann[ann["auto_label"].isna()]
        out["unverified_by_category"] = unv.groupby("category").size().to_dict()
        out["unverified_by_query_type"] = unv.groupby("query_type").size().to_dict()
    return out


@app.post("/classify")
def classify(q: Q):
    return _classify(q.query)


@app.post("/analyze")
def analyze(x: QR):
    return _analyze(x)


def _analyze(x: QR):
    c = _classify(x.query)
    b = bundle()
    df = pd.DataFrame([{"query": x.query, "response": x.response, "category": c["category"], "query_type": c["query_type"]}])
    X = build_matrix(df, ("query", "response"))
    p = float(b["risk"].predict(X, "platt")[0])
    claims = [{"claim": cl, "checkable": is_checkable(cl)} for cl in rule_based_claims(x.response)]
    out = {**c, "p_hallucination": round(p, 3), "risk_band": "high" if p >= 0.3 else "medium" if p >= 0.18 else "low",
           "claims": claims,
           "note": "P(hallucination) is a calibrated estimate from query-taxonomy and response features "
                   "(pilot model trained on HaluEval human labels); it is a risk score, not a verdict."}
    if x.verify:
        try:
            from hallutax.retrieval import WikipediaRetriever, evidence_sufficient
            from hallutax.verify import NLI, Similarity, claim_status
            retr, sim, nli = WikipediaRetriever(), Similarity(), NLI()
            ev = retr.search(x.query, k=5)
            suff = evidence_sufficient(ev)
            texts = [e.text for e in ev]
            for cl in claims:
                if cl["checkable"]:
                    n = nli.score(cl["claim"], texts)
                    s = sim.score(cl["claim"], texts)
                    cl.update({"s_sim": s, **n, "status": claim_status(s, n, suff)})
            out["evidence"] = [e.__dict__ for e in ev]
            out["abstain"] = not suff
        except Exception as e:  # noqa: BLE001
            out["verify_error"] = f"verification unavailable here: {e}"
    return out


@app.post("/ask")
def ask(x: Ask):
    """Answer the query with gpt-4o-mini, then analyze that answer (optionally with the gpt-4o judge)."""
    from hallutax.collect import CONF_PROMPT, SYSTEM
    from hallutax.llm.providers import get_client
    if not x.query.strip():
        return {"error": "Type a question first."}
    if not _ensure_openai_key():
        return {"error": "No OpenAI key found. Put OPENAI_API_KEY=sk-... in hallutax/.env and restart `make api`."}
    try:
        client = get_client(ASK_MODEL)
        g = client.generate(x.query, system=SYSTEM, temperature=0.0)
        conf = None
        c = client.generate(CONF_PROMPT.format(q=x.query, a=g.text[:3000]), temperature=0.0, max_tokens=8, logprobs=False)
        m = re.search(r"\d{1,3}", c.text)
        if m:
            conf = min(100, int(m.group())) / 100
    except Exception as e:  # noqa: BLE001
        return {"error": "OpenAI request failed: " + _safe_err(e)}
    out = _analyze(QR(query=x.query, response=g.text, verify=x.verify))
    out.update({"response": g.text, "answer_model": ASK_MODEL.split(":")[1], "conf_verbal": conf,
                "latency_s": round(g.latency_s, 2)})
    if x.judge:
        try:
            from hallutax.verify import judge
            j = judge(get_client(JUDGE_MODEL), x.query, g.text, [])
            out["judge"] = {**j, "model": JUDGE_MODEL.split(":")[1]}
        except Exception as e:  # noqa: BLE001
            out["judge_error"] = "Judge failed: " + _safe_err(e)
    return out


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return FileResponse(Path(__file__).parent / "dashboard.html")
