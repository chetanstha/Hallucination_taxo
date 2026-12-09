"""End-to-end smoke test of the full pipeline with a fake LLM (no network, no API key).

    pytest -q tests/        (or: python tests/test_pipeline.py)
The fake model answers correctly ~70% of the time so every stage has both classes to work with.
This tests the CODE PATH only - its numbers mean nothing and must never be reported.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hallutax import collect, detect                     # noqa: E402
from hallutax.llm.providers import LLMResult             # noqa: E402


class FakeClient:
    def __init__(self, *a, **k):
        self.rng = random.Random(0)

    def generate(self, prompt, system=None, temperature=0.0, max_tokens=512, logprobs=True):
        if "Reply with only an integer" in prompt:
            return LLMResult(str(self.rng.randint(40, 99)), "fake")
        if "strict fact-checking annotator" in prompt:
            v = self.rng.choice(["hallucinated", "not_hallucinated", "not_hallucinated"])
            return LLMResult(json.dumps({"verdict": v, "types": ["H1"] if v == "hallucinated" else []}), "fake")
        ok = self.rng.random() < 0.7
        txt = "Canberra is the capital of Australia. It was founded in 1913." if ok else \
              "Sydney is the capital of Australia. It was founded in 1788 by Napoleon."
        return LLMResult(txt, "fake", [-0.1, -0.3] if ok else [-1.2, -2.0])


def test_pipeline(tmp_path=Path("/tmp/hallutax_test")):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "corpus").mkdir(exist_ok=True)
    (tmp_path / "corpus/australia.txt").write_text(
        "Canberra is the capital city of Australia. Canberra was founded in 1913 as a planned city. "
        "Sydney is the largest city in Australia and was founded in 1788.")
    q = tmp_path / "q.jsonl"
    src = [json.loads(l) for l in open(ROOT / "data/queries/taxonomy_queries.jsonl")]
    with open(q, "w") as f:
        for r in src[::40]:
            f.write(json.dumps(r) + "\n")
    collect.get_client = FakeClient
    detect.get_client = FakeClient
    resp, ann = tmp_path / "resp.jsonl", tmp_path / "ann.jsonl"
    for p in (resp, ann):
        p.unlink(missing_ok=True)
    sys.argv = ["x", "--queries", str(q), "--models", "fake:a", "fake:b", "--out", str(resp), "--samples", "2"]
    collect.main()
    sys.argv = ["x", "--responses", str(resp), "--out", str(ann), "--judge", "fake:j", "--no-nli",
                "--corpus", str(tmp_path / "corpus")]
    detect.main()
    rows = [json.loads(l) for l in open(ann)]
    assert len(rows) == 2 * len(src[::40]) and all("auto_label" in r for r in rows)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/03_analyze_study.py"), "--annotated", str(ann),
                        "--out", str(tmp_path / "res")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / "res/E1_rate_by_category.csv").exists()
    print("pipeline OK:", len(rows), "annotated responses")


if __name__ == "__main__":
    test_pipeline()
