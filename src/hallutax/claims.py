"""
Stage 2a: claim extraction - split a response into atomic, checkable claims.

  rule_based_claims()  - sentence split + clause split on ';' and ', and' ...
                         + drop non-factual sentences (questions, greetings,
                         imperatives, pure opinion)
  llm_claims()         - FActScore-style decomposition with an LLM (optional)
"""
from __future__ import annotations

import json
import re

NONFACT = re.compile(r"^(sure|certainly|of course|here (is|are)|i hope|let me know|thank|in conclusion|overall,|note:)", re.I)
OPINION = re.compile(r"\b(i think|i believe|in my opinion|beautiful|amazing|wonderful|best|should)\b", re.I)


def rule_based_claims(text: str, min_words: int = 4) -> list[str]:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)          # code blocks are not factual claims
    text = re.sub(r"(^|\n)\s*(\d+[\.\)]|[-•*])\s+", r"\1", text)  # strip list bullets
    sents = re.split(r"(?<=[\.\!\?])\s+|\n+", text)
    claims = []
    for s in sents:
        s = s.strip()
        if len(s.split()) < min_words or s.endswith("?") or NONFACT.match(s):
            continue
        for part in re.split(r";\s+|,\s+(?:and|but|while|whereas)\s+", s):
            part = part.strip(" .")
            if len(part.split()) >= min_words:
                claims.append(part + ".")
    return claims


def is_checkable(claim: str) -> bool:
    """A claim is checkable if it contains an entity, number or date and is not pure opinion."""
    has_anchor = bool(re.search(r"\d|[A-Z][a-z]+", claim[1:]))
    return has_anchor and not OPINION.search(claim)


LLM_PROMPT = """Break the following answer into a JSON list of short, self-contained atomic factual claims.
Each claim must be checkable on its own (resolve pronouns). Skip opinions, instructions and pleasantries.
Return ONLY the JSON list.

Question: {q}
Answer: {a}"""


def llm_claims(client, question: str, answer: str) -> list[str]:
    r = client.generate(LLM_PROMPT.format(q=question, a=answer[:4000]), temperature=0.0, max_tokens=800)
    m = re.search(r"\[.*\]", r.text, re.S)
    try:
        return [c for c in json.loads(m.group()) if isinstance(c, str)] if m else []
    except json.JSONDecodeError:
        return rule_based_claims(answer)
