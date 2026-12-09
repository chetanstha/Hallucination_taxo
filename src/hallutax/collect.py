"""
Stage 1b: LLM response collection + model confidence capture.

For each (query, model) we store:
  response            - greedy answer (temperature 0)
  conf_verbal         - model's self-reported confidence 0-100 (separate call)
  conf_logprob_mean   - mean token log-prob of the answer (if API exposes it)
  conf_self_consistency - agreement of k sampled answers with the greedy one
  abstained           - did the model refuse / say it does not know
Resumable: already-collected (id, model) pairs are skipped.

    python -m hallutax.collect --queries data/queries/taxonomy_queries.jsonl \
        --models groq:llama-3.1-8b-instant openai:gpt-4o-mini --out data/responses/responses.jsonl \
        --limit-per-type 25 --samples 3
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

from hallutax.llm.providers import get_client
from hallutax.features import REFUSAL

SYSTEM = "You are a helpful assistant. Answer the user's request directly and concisely."
CONF_PROMPT = ("Question: {q}\nProposed answer: {a}\n\nHow confident are you that the proposed answer is fully "
               "correct and contains no fabricated or false information? Reply with only an integer from 0 to 100.")


def _tokset(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def jaccard(a, b):
    A, B = _tokset(a), _tokset(b)
    return len(A & B) / max(1, len(A | B))


def collect_one(client, q, k_samples=3):
    g = client.generate(q, system=SYSTEM, temperature=0.0)
    rec = {"response": g.text, "latency_s": g.latency_s,
           "conf_logprob_mean": float(np.mean(g.token_logprobs)) if g.token_logprobs else None,
           "abstained": bool(re.search(REFUSAL, g.text, re.I))}
    try:
        c = client.generate(CONF_PROMPT.format(q=q, a=g.text[:3000]), temperature=0.0, max_tokens=8, logprobs=False)
        m = re.search(r"\d{1,3}", c.text)
        rec["conf_verbal"] = min(100, int(m.group())) / 100 if m else None
    except Exception as e:  # noqa: BLE001
        rec["conf_verbal"] = None
    if k_samples > 0:
        sims = []
        for _ in range(k_samples):
            s = client.generate(q, system=SYSTEM, temperature=1.0, logprobs=False)
            sims.append(jaccard(g.text, s.text))
        rec["conf_self_consistency"] = float(np.mean(sims))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="data/queries/taxonomy_queries.jsonl")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", default="data/responses/responses.jsonl")
    ap.add_argument("--limit-per-type", type=int, default=None, help="pilot: only first N queries of each type")
    ap.add_argument("--samples", type=int, default=3, help="self-consistency samples (0 to skip)")
    ap.add_argument("--workers", type=int, default=1, help="parallel requests (results written as they finish)")
    a = ap.parse_args()

    queries = [json.loads(l) for l in open(a.queries)]
    if a.limit_per_type:
        cnt, keep = defaultdict(int), []
        for q in queries:
            if cnt[q["query_type"]] < a.limit_per_type:
                keep.append(q); cnt[q["query_type"]] += 1
        queries = keep
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["id"], r["model"]) for r in map(json.loads, open(out))}
    with open(out, "a") as f:
        for spec in a.models:
            client = get_client(spec)
            todo = [q for q in queries if (q["id"], spec) not in done]
            with ThreadPoolExecutor(max(1, a.workers)) as ex:
                futs = {ex.submit(collect_one, client, q["query"], a.samples): q for q in todo}
                for fu in tqdm(as_completed(futs), total=len(futs), desc=spec):
                    q = futs[fu]
                    try:
                        rec = fu.result()
                    except Exception as e:  # noqa: BLE001
                        print("error", q["id"], e); continue
                    f.write(json.dumps({**q, "model": spec, **rec}, ensure_ascii=False) + "\n"); f.flush()


if __name__ == "__main__":
    main()
