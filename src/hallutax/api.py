"""
FastAPI prototype + built-in dashboard.

    uvicorn hallutax.api:app --reload --app-dir src      ->  http://127.0.0.1:8000

Endpoints
  GET  /                       dashboard (taxonomy, pilot results, live analyser)
  GET  /taxonomy               the 3-tier taxonomy + H1-H7
  GET  /results                pilot results (category / type rates, risk-model metrics)
  POST /classify   {query}     -> category, query type, historical hallucination rate
  POST /analyze    {query, response, verify?: bool}
                               -> category/type, claims, P(hallucination) from the calibrated
                                  risk model, and (verify=true + models installed) evidence + NLI
"""
from __future__ import annotations

import json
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
app = FastAPI(title="Query-Based Hallucination Taxonomy API", version="1.0")
if (ROOT / "figures").exists():
    app.mount("/figures", StaticFiles(directory=ROOT / "figures"), name="figures")


@lru_cache
def bundle():
    b = joblib.load(ROOT / "models/pilot_bundle.joblib")
    b["hybrid"] = HybridClassifier(b["ml"])
    return b


class Q(BaseModel):
    query: str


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


@app.post("/classify")
def classify(q: Q):
    return _classify(q.query)


@app.post("/analyze")
def analyze(x: QR):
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


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return FileResponse(Path(__file__).parent / "dashboard.html")
