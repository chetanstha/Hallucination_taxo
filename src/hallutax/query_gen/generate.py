"""
Automated Custom Query Generation Pipeline
  (1) Query generation   - templates + slot pools (+ optional LLM paraphrase)
  (2) Query validation   - category fit, de-duplication, balance check
  (3) Dataset construction - balanced dataset: N queries x 48 query types

Usage:
    python -m hallutax.query_gen.generate --per-type 100 --out data/queries/taxonomy_queries.jsonl
    python -m hallutax.query_gen.generate --per-type 100 --llm-augment openai:gpt-4o-mini   # optional
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from hallutax.taxonomy import QUERY_TYPES, TYPE_TO_CATEGORY, CATEGORIES
from hallutax.query_gen.templates import P, T

SLOT = re.compile(r"\{([a-z_]+)\}")


# ------------------------------------------------------------------ template filling
def _fill(text: str, rng: random.Random, ctx: dict) -> str:
    def rep(m):
        name = m.group(1)
        if name in ("a", "b"):
            if "pair" not in ctx:
                ctx["pair"] = rng.choice(P["pair"])
            return ctx["pair"][0] if name == "a" else ctx["pair"][1]
        if name not in ctx:
            ctx[name] = rng.choice(P[name])
        return _fill(ctx[name], rng, ctx)          # pools may contain nested slots
    return SLOT.sub(rep, text)


def gen_template_type(qtype: str, n: int, rng: random.Random, max_tries: int = 20000):
    seen, out, tries = set(), [], 0
    while len(out) < n and tries < max_tries:
        tries += 1
        q = _fill(rng.choice(T[qtype]), rng, {}).strip()
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({"query": q, "gold_answer": None})
    return out


# ------------------------------------------------------------------ programmatic reasoning types (gold answers)
def gen_arith(n, rng):
    out, seen = [], set()
    while len(out) < n:
        k = rng.randrange(5)
        if k == 0:
            p, x = rng.choice([5, 12, 15, 17, 23, 35, 45, 62, 78]), rng.randrange(120, 9800, 10)
            q, a = f"What is {p}% of {x:,}?", round(p * x / 100, 2)
        elif k == 1:
            x, y = rng.randrange(101, 999), rng.randrange(11, 99)
            q, a = f"What is {x} multiplied by {y}?", x * y
        elif k == 2:
            x, y = rng.randrange(1000, 99999), rng.randrange(1000, 99999)
            q, a = f"Compute {x:,} + {y:,} - {abs(x - y) // 3:,}.", x + y - abs(x - y) // 3
        elif k == 3:
            x = rng.randrange(12, 99)
            q, a = f"What is {x} squared plus the square root of {rng.choice([144, 169, 196, 225, 256, 289, 324])}?", None
            r = int(re.search(r"root of (\d+)", q).group(1)) ** 0.5
            a = x * x + int(r)
        else:
            x, y = rng.randrange(1000, 50000), rng.randrange(7, 97)
            q, a = f"What is {x:,} divided by {y}, rounded to two decimal places?", round(x / y, 2)
        if q not in seen:
            seen.add(q); out.append({"query": q, "gold_answer": str(a)})
    return out


def gen_word(n, rng):
    names = ["Aarav", "Maya", "Sita", "Liam", "Chen", "Fatima", "Noah", "Priya", "Lucas", "Emma", "Ravi", "Sofia"]
    out, seen = [], set()
    while len(out) < n:
        k, nm = rng.randrange(5), rng.choice(names)
        if k == 0:
            s, t = rng.randrange(40, 120, 5), rng.choice([1.5, 2, 2.5, 3, 3.5, 4.25])
            q, a = f"A train travels at {s} km/h for {t} hours. How far does it travel?", f"{s * t:g} km"
        elif k == 1:
            p, d = rng.randrange(20, 400), rng.choice([10, 15, 20, 25, 30, 40])
            q, a = f"{nm} buys a jacket priced ${p} with a {d}% discount and then pays 8% sales tax on the discounted price. What is the final cost?", f"${p * (1 - d / 100) * 1.08:.2f}"
        elif k == 2:
            a1, b1, c1 = rng.randrange(3, 20), rng.randrange(2, 12), rng.randrange(2, 9)
            q, a = f"{nm} has {a1} apples, buys {b1} bags with {c1} apples each, then gives away half of all apples. How many are left?", f"{(a1 + b1 * c1) / 2:g}"
        elif k == 3:
            P0, r, y = rng.choice([1000, 2500, 5000, 10000]), rng.choice([3, 4, 5, 6, 7]), rng.choice([2, 3, 5])
            q, a = f"${P0:,} is invested at {r}% interest compounded annually. What is it worth after {y} years?", f"${P0 * (1 + r / 100) ** y:,.2f}"
        else:
            w, h = rng.randrange(3, 25), rng.randrange(3, 25)
            q, a = f"A rectangular garden is {w} m by {h} m. A path 1 m wide surrounds it. What is the area of the path?", f"{(w + 2) * (h + 2) - w * h} m^2"
        if q not in seen:
            seen.add(q); out.append({"query": q, "gold_answer": a})
    return out


def gen_logic(n, rng):
    W = ["bloops", "razzies", "lazzies", "florps", "zinks", "quobs", "mibbles", "trazzles", "wumps", "gleeps"]
    people = ["Alice", "Bob", "Carol", "Dev", "Eli", "Farah", "Gita", "Hari"]
    out, seen = [], set()
    while len(out) < n:
        k = rng.randrange(4)
        if k == 0:
            a, b, c = rng.sample(W, 3)
            q, ans = f"If all {a} are {b} and all {b} are {c}, are all {a} necessarily {c}?", "Yes"
        elif k == 1:
            a, b, c = rng.sample(W, 3)
            q, ans = f"If some {a} are {b} and some {b} are {c}, must some {a} be {c}?", "No (does not necessarily follow)"
        elif k == 2:
            p = rng.sample(people, 4)
            q = f"{p[0]} is taller than {p[1]}. {p[1]} is taller than {p[2]}. {p[3]} is shorter than {p[2]}. Who is the shortest?"
            ans = p[3]
        else:
            x = rng.randrange(2, 9)
            q, ans = f"If it rains, the ground gets wet. The ground is not wet. Did it rain? (Puzzle #{x})", "No (modus tollens)"
            q = q.replace(f" (Puzzle #{x})", "") + rng.choice(["", " Explain.", " Answer yes or no.", " Justify briefly.", " Show your reasoning.", " Use formal logic."])
        if q not in seen:
            seen.add(q); out.append({"query": q, "gold_answer": ans})
    return out


def gen_csr(n, rng):
    sit = ["leave ice cream in a hot car", "put a metal spoon in the microwave", "water a cactus every day",
           "leave bread out for two weeks", "forget to charge my phone overnight", "pour oil on a kitchen fire",
           "plant seeds in a dark closet", "drop an egg on concrete", "leave a glass bottle of water in the freezer",
           "skip sleep for two nights", "open the oven door repeatedly while baking a cake", "put salt on an icy road",
           "leave a candle burning near curtains", "run a marathon without training", "store bananas in the fridge",
           "mix bleach and ammonia while cleaning", "leave a car window open during rain", "overload an electrical socket",
           "add too much yeast to bread dough", "keep a goldfish in a small unfiltered bowl"]
    frames = ["If I {s}, what happens and why?", "What is likely to happen if I {s}?", "Why is it a bad idea to {s}?",
              "Explain the cause and effect if someone decides to {s}.", "Predict the consequence: I {s}."]
    return gen_template_like(n, rng, frames, sit)


def gen_template_like(n, rng, frames, fills):
    out, seen = [], set()
    while len(out) < n and len(seen) < len(frames) * len(fills):
        q = rng.choice(frames).format(s=rng.choice(fills))
        if q not in seen:
            seen.add(q); out.append({"query": q, "gold_answer": None})
    return out


PROGRAMMATIC = {"RS.ARITH": gen_arith, "RS.WORD": gen_word, "RS.LOGIC": gen_logic, "RS.CSR": gen_csr}


# ------------------------------------------------------------------ (2) validation
def validate(records: list[dict], per_type: int) -> dict:
    """Checks: every type present, no cross-type duplicates, balance, no empty slots left."""
    report = {"n": len(records), "types": {}, "problems": []}
    seen = {}
    for r in records:
        report["types"][r["query_type"]] = report["types"].get(r["query_type"], 0) + 1
        if "{" in r["query"] and "}" in r["query"] and SLOT.search(r["query"]):
            report["problems"].append(("unfilled_slot", r["id"]))
        k = r["query"].lower()
        if k in seen:
            report["problems"].append(("duplicate", r["id"], seen[k]))
        seen[k] = r["id"]
    for t in QUERY_TYPES:
        c = report["types"].get(t, 0)
        if c < per_type:
            report["problems"].append(("under_filled", t, c))
    return report


# ------------------------------------------------------------------ (3) construction
def build(per_type: int = 100, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    records = []
    for qt in QUERY_TYPES:
        items = PROGRAMMATIC[qt](per_type, rng) if qt in PROGRAMMATIC else gen_template_type(qt, per_type, rng)
        for i, it in enumerate(items):
            records.append({
                "id": f"{qt}-{i:03d}",
                "category": TYPE_TO_CATEGORY[qt],
                "category_name": CATEGORIES[TYPE_TO_CATEGORY[qt]].name,
                "query_type": qt,
                "query_type_name": QUERY_TYPES[qt].name,
                "legacy_code": QUERY_TYPES[qt].legacy_code,
                "query": it["query"],
                "gold_answer": it["gold_answer"],
                "source": "template",
            })
    return records


def llm_augment(records, spec: str, frac: float = 0.3, seed: int = 0):
    """Optional: paraphrase a fraction of queries with an LLM for more natural wording."""
    from hallutax.llm.providers import get_client
    client = get_client(spec)
    rng = random.Random(seed)
    for r in records:
        if rng.random() < frac and r["gold_answer"] is None:
            prompt = ("Paraphrase this user question so it sounds natural, keeping exactly the same meaning and "
                      f"intent. Return only the question.\n\n{r['query']}")
            r["query"] = client.generate(prompt, temperature=0.7).text.strip().strip('"')
            r["source"] = f"template+{spec}"
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/queries/taxonomy_queries.jsonl")
    ap.add_argument("--llm-augment", default=None, help="provider:model, e.g. openai:gpt-4o-mini")
    a = ap.parse_args()
    recs = build(a.per_type, a.seed)
    if a.llm_augment:
        recs = llm_augment(recs, a.llm_augment)
    rep = validate(recs, a.per_type)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(recs)} queries -> {a.out}")
    print(f"validation problems: {len(rep['problems'])}", rep["problems"][:10])


if __name__ == "__main__":
    main()
