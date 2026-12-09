# Query-Based Taxonomy and Characterization of Hallucinations in LLMs

**Chetan Shrestha & Saubhagya Jung Karki**. Course project, advised by Prof. Diksha Shukla

The project studies **which kinds of user queries make LLMs hallucinate**, not only whether a single answer
is hallucinated. Following Prof. Shukla's feedback, queries are organised in a **three-tier taxonomy**:

```
Category (12)  →  Query type (4 per category = 48)  →  Example queries (100 per type = 4,800)
```

Every response is checked by the hallucination-detection pipeline (claims → evidence → similarity / NLI /
LLM-judge → label + H1–H7 type). Results are reported **per category and per query type**, alongside the
overall rate.

---

## 1. Results already in this repo (real data, reproducible offline)

Our taxonomy was applied to **HaluEval-general**: 4,507 real user queries answered by ChatGPT. Human
annotators labelled each answer as hallucinated or not. Run `make pilot` to reproduce everything below.

| | |
|---|---|
| Overall hallucination rate | **18.1 %** (815 / 4,507; 95 % CI 17.0–19.2 %) |
| Category × hallucination | χ² = 93.7, df = 11, p = 3×10⁻¹⁵, Cramér's V = 0.14 |
| Query type × hallucination (types n ≥ 40) | χ² = 160.5, df = 22, p = 5×10⁻²³, V = 0.20 |
| Highest-risk category | **Citation & Attribution 36.4 %** (n = 107) |
| Lowest-risk category | **Content Generation 11.9 %** (n = 1,458) |
| Highest-risk query types (n ≥ 40) | Structured data/tables 40.8 %, Financial 40.6 %, URLs/legal/identifiers 38.0 % |
| Queries that contain a URL | 50.0 % hallucinated (n = 64) vs 17.6 % without |
| Risk model (LR, test n = 902): query-only / response-only / combined AUROC | 0.636 / 0.633 / **0.676** (95 % CI 0.63–0.72) |
| Calibration (combined, test) | ECE 0.017 uncalibrated, 0.024 Platt, 0.040 isotonic; Brier 0.138 vs 0.148 base-rate |
| Query classifier vs 150 hand-labelled queries | 68 % category accuracy, Cohen's κ = 0.60 |

Figures are in `figures/` and tables in `results/`.

**Caveats** (please keep these on the poster and in the report):
* The 150-query validation set was labelled by one person. That labelling also informed one fix to the rule
  order (text-transformation rules now run before citation rules), so 68 % is an optimistic estimate. A second
  annotator should label the same 150 queries so that inter-annotator κ can be reported.
* Some categories are rare in HaluEval: Long-tail n = 7, Premise traps n = 38. For these, our own 4,800-query
  set (balanced at 100 per type) is required.
* HaluEval gives one binary label per answer and no H1–H7 type. Type-level characterisation comes from the
  full pipeline (section 3).
* The logistic regression was already well calibrated. Platt and isotonic scaling did not improve ECE, and
  isotonic overfits the 901-example calibration split. This is reported as a finding.

## 2. Repository layout

```
src/hallutax/
  taxonomy.py            12 categories × 4 query types, H1–H7, claim statuses
  query_gen/templates.py slot pools + templates for every query type
  query_gen/generate.py  (1) generation → (2) validation → (3) balanced dataset; optional LLM paraphrase
  classify.py            rule + TF-IDF/LR hybrid classifier: new query → category & type
  llm/providers.py       OpenAI, Groq, Ollama, Together, Gemini, Anthropic clients (+ token log-probs)
  collect.py             answers + verbalised confidence + log-prob + self-consistency + abstention
  claims.py              atomic claim extraction (rule-based or LLM, FActScore-style)
  retrieval.py           Wikipedia / local BM25 evidence with provenance + sufficiency check
  verify.py              similarity (SBERT), NLI (RoBERTa-MNLI), LLM-judge (H1–H7), gold-answer check
  detect.py              full stage-2 driver → labels, H-types, sig_* features
  features.py            query / response / signal feature groups
  risk_model.py          logistic regression + Platt / isotonic calibration
  metrics.py             Wilson CI, χ², Cramér's V, ECE, Brier, AUROC/AUPRC, selective risk
  datasets.py            HaluEval / TruthfulQA loaders (TruthfulQA categories mapped to our types)
  api.py + dashboard.html FastAPI prototype + interactive dashboard
scripts/
  02_halueval_category_analysis.py   pilot study (section 1)
  03_analyze_study.py                E1–E6 on your own collected data
  05_export_annotation_sheet.py      annotation sheets for the two annotators
  06_agreement.py                    Cohen's κ + merge agreed human labels
data/queries/taxonomy_queries.jsonl  the 4,800-query dataset
data/annotations/                    manual labels for classifier validation
results/  figures/  models/          outputs
tests/test_pipeline.py               end-to-end smoke test with a fake LLM (no API key needed)
```

## 3. How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make queries        # 4,800 queries
make pilot          # HaluEval category-wise results + figures (≈1 min, offline)
make test           # whole pipeline with a fake LLM
make api            # dashboard on http://127.0.0.1:8000
```

**The full study** needs at least one LLM API key (Groq and Gemini have free tiers), or Ollama running locally:

```bash
export GROQ_API_KEY=...  GEMINI_API_KEY=...  OPENAI_API_KEY=...
# pilot first: 25 queries per type × 48 types = 1,200 queries per model
PYTHONPATH=src python -m hallutax.collect --models groq:llama-3.1-8b-instant gemini:gemini-1.5-flash \
        --limit-per-type 25 --samples 3
PYTHONPATH=src python -m hallutax.detect --judge openai:gpt-4o-mini   # judge ≠ evaluated models
python scripts/05_export_annotation_sheet.py --k 5                     # 240 rows for each annotator
python scripts/06_agreement.py annotation/sheet_annotator_A.csv annotation/sheet_annotator_B.csv \
        --annotated data/annotated/annotated.jsonl
python scripts/03_analyze_study.py --label-col auto_label              # or `label` for the human subset
```

Then drop `--limit-per-type` to run all 4,800 queries. The collection step is resumable.

## 4. Experiments

| Exp | Question | Where |
|---|---|---|
| E1 | Hallucination rate per category / query type | pilot ✔, `03_analyze_study.py` |
| E2 | Which H1–H7 types occur in which categories | `03_analyze_study.py` (needs judge / human types) |
| E3 | Cross-model comparison | `03_analyze_study.py` |
| E4 | Confidence vs correctness (over- and under-confidence) | `03_analyze_study.py` |
| E5 | Calibrated P(hallucination) | pilot ✔ |
| E6 | Ablation: query / response / signals / combined | pilot ✔ (query, response, combined) |

## 5. Task ownership (Prof. Shukla asked for this in the final report)

See `TASK_OWNERSHIP.md` and edit it so that it reflects who actually did what.
