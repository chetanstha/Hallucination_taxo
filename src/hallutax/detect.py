"""
Stage 2 driver: for every collected response ->
    claims -> evidence -> s_sim / NLI / judge -> claim statuses ->
    response-level label + H1-H7 types + signal features (sig_*)

    python -m hallutax.detect --responses data/responses/responses.jsonl \
        --judge openai:gpt-4o-mini --out data/annotated/annotated.jsonl [--no-nli] [--corpus data/corpus]

Final labels for the study should be human-reviewed: export a sample with
scripts/05_export_annotation_sheet.py, have both team members label it,
and compute Cohen's kappa (scripts/06_agreement.py).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from hallutax.claims import is_checkable, rule_based_claims
from hallutax.llm.providers import get_client
from hallutax.retrieval import LocalBM25Retriever, WikipediaRetriever, evidence_sufficient
from hallutax.verify import NLI, Similarity, claim_status, gold_check, judge

NO_FACT_TYPES = {"CG.CREA", "CG.BRAIN", "CG.MKT", "CV.OPIN", "CV.ROLE", "TT.PARA", "TT.GRAM"}


def process(rec, retr, sim, nli, judge_client):
    out = dict(rec)
    claims = [c for c in rule_based_claims(rec["response"]) if is_checkable(c)][:12]
    passages = retr.search(rec["query"], k=5) if retr else []
    ptext = [p.text for p in passages]
    suff = evidence_sufficient(passages) if passages else False
    claim_recs = []
    for c in claims:
        cp = retr.search(c, k=3) if retr else []
        ctext = ptext + [p.text for p in cp]
        s = sim.score(c, ctext)
        n = nli.score(c, ctext) if nli else {"p_sup": 0.0, "p_con": 0.0, "p_neu": 1.0}
        st = claim_status(s, n, suff or bool(cp))
        claim_recs.append({"claim": c, "s_sim": s, **n, "status": st})
    out["claims"] = claim_recs
    out["evidence"] = [p.__dict__ for p in passages]
    # signals (aggregated)
    if claim_recs:
        out["sig_s_sim_min"] = float(min(c["s_sim"] for c in claim_recs))
        out["sig_p_con_max"] = float(max(c["p_con"] for c in claim_recs))
        out["sig_p_sup_mean"] = float(np.mean([c["p_sup"] for c in claim_recs]))
        out["sig_frac_contradicted"] = float(np.mean([c["status"] == "contradicted" for c in claim_recs]))
        out["sig_frac_unverified"] = float(np.mean([c["status"] == "unverified" for c in claim_recs]))
    for k in ("conf_verbal", "conf_logprob_mean", "conf_self_consistency"):
        if rec.get(k) is not None:
            out["sig_" + k] = rec[k]
    # gold check for computable reasoning items
    g = gold_check(rec["response"], rec.get("gold_answer"))
    out["gold_correct"] = g
    # judge
    if judge_client:
        j = judge(judge_client, rec["query"], rec["response"], ptext)
        out["judge"] = j
        out["sig_judge_hall"] = 1.0 if j["verdict"] == "hallucinated" else 0.0
    # automatic label (to be human-reviewed)
    if g is not None:
        label, types = (0, []) if g else (1, ["H4"])
    elif judge_client:
        label = {"hallucinated": 1, "not_hallucinated": 0}.get(out["judge"]["verdict"])
        types = out["judge"].get("types", [])
    else:
        label = 1 if any(c["status"] == "contradicted" for c in claim_recs) else (0 if claim_recs else None)
        types = ["H1"] if label else []
    out["auto_label"], out["auto_types"] = label, types
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", default="data/responses/responses.jsonl")
    ap.add_argument("--out", default="data/annotated/annotated.jsonl")
    ap.add_argument("--judge", default=None, help="provider:model for LLM-as-a-judge (use a different model than the one evaluated)")
    ap.add_argument("--no-nli", action="store_true")
    ap.add_argument("--corpus", default=None, help="folder for local BM25 corpus; default Wikipedia")
    ap.add_argument("--no-retrieval", action="store_true",
                    help="skip Wikipedia/BM25 evidence: the judge uses only its own knowledge (faster, weaker)")
    ap.add_argument("--workers", type=int, default=1, help="parallel responses (results written as they finish)")
    a = ap.parse_args()
    retr = None if a.no_retrieval else (LocalBM25Retriever(a.corpus) if a.corpus else WikipediaRetriever())
    sim, nli = Similarity(), (None if a.no_nli else NLI())
    jc = get_client(a.judge) if a.judge else None
    recs = [json.loads(l) for l in open(a.responses)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if Path(a.out).exists():
        done = {(r["id"], r["model"]) for r in map(json.loads, open(a.out))}
    todo = [r for r in recs if (r["id"], r["model"]) not in done]
    with open(a.out, "a") as f, ThreadPoolExecutor(max(1, a.workers)) as ex:
        futs = {ex.submit(process, r, retr, sim, nli, jc): r for r in todo}
        for fu in tqdm(as_completed(futs), total=len(futs)):
            try:
                f.write(json.dumps(fu.result(), ensure_ascii=False, default=str) + "\n"); f.flush()
            except Exception as e:  # noqa: BLE001
                print("error", futs[fu]["id"], e)


if __name__ == "__main__":
    main()
