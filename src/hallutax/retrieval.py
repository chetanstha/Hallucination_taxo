"""
Stage 2b: evidence retrieval (RAG). Benchmarks are for evaluation only;
evidence for any (including unseen) query comes from here.

  WikipediaRetriever - MediaWiki search API -> page extracts -> passages
  LocalBM25Retriever - your own trusted corpus (folder of .txt/.md files)
  Both return top-k passages with provenance (source, title, url, retrieved_at).
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from pathlib import Path

import requests
import time


@dataclass
class Passage:
    text: str
    source: str
    title: str
    url: str
    score: float
    retrieved_at: str


def _chunks(text, size=80, overlap=20):
    w = text.split()
    for i in range(0, max(1, len(w) - overlap), size - overlap):
        yield " ".join(w[i:i + size])


def _rank(query, passages, k):
    """Rank passages by BM25 against the query."""
    from rank_bm25 import BM25Okapi
    tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())   # noqa: E731
    bm = BM25Okapi([tok(p.text) for p in passages])
    sc = bm.get_scores(tok(query))
    for p, s in zip(passages, sc):
        p.score = float(s)
    return sorted(passages, key=lambda p: -p.score)[:k]


class WikipediaRetriever:
    API = "https://en.wikipedia.org/w/api.php"
    UA = {"User-Agent": "hallutax-research/1.1 (university course project on LLM hallucination; python-requests)"}

    def _get(self, params, retries=6):
        """GET the MediaWiki API; on 429/5xx wait (honouring Retry-After) and retry."""
        for i in range(retries):
            r = requests.get(self.API, params=params, headers=self.UA, timeout=30)
            if r.status_code == 429 or r.status_code >= 500:
                wait = r.headers.get("Retry-After")
                time.sleep(float(wait) if wait and wait.isdigit() else 2 ** i * 2)
                continue
            r.raise_for_status()
            return r.json()
        r.raise_for_status()
        return r.json()

    def search(self, query, k=5, n_pages=3):
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        r = self._get({"action": "query", "list": "search", "srsearch": query, "srlimit": n_pages, "format": "json"})
        titles = [h["title"] for h in r.get("query", {}).get("search", [])]
        if not titles:
            return []
        ex = self._get({"action": "query", "prop": "extracts", "explaintext": 1,
                        "titles": "|".join(titles), "format": "json"})
        passages = []
        for pg in ex.get("query", {}).get("pages", {}).values():
            url = "https://en.wikipedia.org/wiki/" + pg["title"].replace(" ", "_")
            for c in _chunks(pg.get("extract", "")):
                passages.append(Passage(c, "wikipedia", pg["title"], url, 0.0, now))
        return _rank(query, passages, k) if passages else []


class LocalBM25Retriever:
    def __init__(self, folder):
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        self.passages = []
        for f in Path(folder).rglob("*"):
            if f.suffix in (".txt", ".md"):
                for c in _chunks(f.read_text(errors="ignore")):
                    self.passages.append(Passage(c, "local", f.stem, str(f), 0.0, now))

    def search(self, query, k=5):
        import copy
        return _rank(query, [copy.copy(p) for p in self.passages], k) if self.passages else []


def evidence_sufficient(passages, min_score=3.0) -> bool:
    """Crude sufficiency check: at least one passage with a meaningful BM25 score."""
    return any(p.score >= min_score for p in passages)
