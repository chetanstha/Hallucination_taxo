# Query-Based Taxonomy and Characterization of Hallucinations in LLMs

**Chetan Shrestha & Saubhagya Jung Karki**. Final project for Introduction to AI, Department of Electrical
Engineering and Computer Science, University of Wyoming. Advisor: Prof. Diksha Shukla.

The project studies **which kinds of user queries make LLMs hallucinate**, not only whether a single answer
is hallucinated. Following Prof. Shukla's feedback, queries are organised in a **three-tier taxonomy**:

```
Category (12)  →  Query type (4 per category = 48)  →  Example queries (100 per type = 4,800)
```

Every response is checked by the hallucination-detection pipeline (claims → evidence → similarity / NLI /
LLM-judge → label + H1–H7 type). Results are reported **per category and per query type**, alongside the
overall rate.

There are **two separate result sets**. Keep them apart in the poster and the report:

| | A · HaluEval pilot | B · Our query run |
|---|---|---|
| Queries | 4,507 real user queries (HaluEval-general) | 1,200 of our own queries (25 per query type) |
| Model answering | ChatGPT (from HaluEval) | gpt-4o-mini |
| Labels | **human** annotators | **LLM judge** (gpt-4o), not human labels |
| Outputs | `results/*.csv`, `results/summary.json`, `figures/fig1-4` | `results/study/`, `figures/study/S1-S4` |

### Quick start

```bash
git clone https://github.com/chetanstha/Hallucination_taxo.git
cd Hallucination_taxo
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
make test     # prints "pipeline OK"
make api      # dashboard at http://127.0.0.1:8000
```

All results and figures are included, so the dashboard works without an API key. A key is only needed for
the live "Try a query" tab and for new model runs (see [How to run](#4-how-to-run)).

---

## 1. Result A: HaluEval pilot (human labels)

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
* Some categories are rare in HaluEval: Long-tail n = 7, Premise traps n = 38. Result B uses our own balanced
  query set to cover them.
* HaluEval gives one binary label per answer and no H1–H7 type. Type-level results come from Result B.
* The logistic regression was already well calibrated. Platt and isotonic scaling did not improve ECE, and
  isotonic overfits the 901-example calibration split. This is reported as a finding.

## 2. Result B: our own queries (LLM-judge labels)

1,200 queries from our dataset (25 per query type, all 48 types) were answered by **gpt-4o-mini** and labelled
by a **gpt-4o judge without external evidence**. These are LLM-judge labels (`auto_label`), **not human
labels**. All numbers come from `results/study/poster_numbers.json` and `results/study/*.csv`.

| | |
|---|---|
| Responses labelled | 1,036 of 1,200 (164 the judge marked “unverified” are excluded) |
| Overall hallucination rate | **4.1 %** (95 % CI 3.0–5.4 %) |
| Category × hallucination | χ² = 61.2, df = 11, p = 5.7×10⁻⁹, Cramér's V = 0.24 |
| Highest-risk category | **Citation & Attribution 20.5 %** (n = 44) |
| Lowest-risk categories | Text Transformation 0.0 % (n = 99), Information Retrieval 0.0 % (n = 93) |
| Most common hallucination type | H2 Fabrication |
| Confidence vs correctness (E4) | mean stated confidence 0.954, accuracy 0.959, ECE 0.035; confidently wrong (confidence ≥ 0.8 and hallucinated) 2.0 % |

**Caveats:**
* Labels come from an LLM judge, not people. A human-labelled sample (section 5) is needed to show how far
  they can be trusted.
* The 164 “unverified” answers are concentrated in the riskiest types (Statistics with Sources 24 of 25,
  Academic References 21 of 25, Non-existent Entity 20 of 25). Without evidence the judge often could not
  decide, so rates for those types are undercounted and some rest on very small n (shown as “small n” in the
  dashboard). The overall 4.1 % is therefore likely a lower bound.
* The judge ran without Wikipedia evidence because Wikipedia's API rate limit (HTTP 429) made evidence
  retrieval take about 7 hours. NLI was not used.
* One model (gpt-4o-mini) and 25 queries per type. The full set is 100 per type.

## 3. Dashboard

```bash
make api      # http://127.0.0.1:8000   (stop with Ctrl+C)
```

Styled like the poster, with five tabs: **Overview** (A vs B by category), **Result A**, **Result B**,
**Try a query** and **Taxonomy**. Every number is read from the result files. A link such as
`http://127.0.0.1:8000/#study` opens a tab directly.

**Try a query** accepts any question. Leave the response box empty and gpt-4o-mini answers it, then the
gpt-4o judge labels the answer and the risk model scores it. You can also paste an answer from any chatbot
to check it. The risk score estimates how risky this *kind* of question is (trained on the HaluEval pilot);
the judge checks the actual content, so the two can disagree. Each question costs a few OpenAI calls.

If `make api` says “Address already in use”, another server is still running: `lsof -ti tcp:8000 | xargs kill`.

## 4. How to run

### Setup (once)
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```
For the OpenAI steps and the live "Try a query" tab, copy the template and add your own key
(no space after `=`). `.env` is git-ignored; never put a real key in `.env.example`.
```bash
cp .env.example .env      # then edit: OPENAI_API_KEY=sk-...
```

### Offline
```bash
make test     # whole pipeline with a fake LLM, prints "pipeline OK" (its numbers are meaningless)
make pilot    # Result A: HaluEval category-wise results + figures (about 1 min)
make queries  # regenerate the 4,800-query dataset
```

### Result B (uses OpenAI)
```bash
export OPENAI_API_KEY="$(grep -E '^OPENAI_API_KEY=' .env | cut -d= -f2- | tr -d ' \"\r')"
make collect   # gpt-4o-mini answers 1,200 queries (+ stated confidence)
make detect    # gpt-4o judge -> data/annotated/annotated_judge_only.jsonl
make analyze   # results/study/E*.csv, summary.json
make figures   # figures/study/S1-S4, results/study/poster_numbers.json
```
* `collect` and `detect` are **resumable**: rerun after a crash or rate limit and they skip finished work.
  Don't delete the data files.
* `--workers 8` runs requests in parallel. `detect --no-retrieval` skips Wikipedia evidence; without it,
  evidence retrieval is slow because of Wikipedia's rate limit.
* To run all 4,800 queries, remove `--limit-per-type 25` from the `collect` target (4× the cost and time).
* Other models (Groq, Gemini, Ollama, Together, Anthropic) work through `--models provider:model`. The judge
  must be a different, stronger model than the one being evaluated.

### Human labels (planned)
```bash
python scripts/05_export_annotation_sheet.py --k 5     # 240 rows for each annotator
python scripts/06_agreement.py annotation/sheet_annotator_A.csv annotation/sheet_annotator_B.csv \
        --annotated data/annotated/annotated_judge_only.jsonl
python scripts/03_analyze_study.py --annotated data/annotated/annotated_judge_only.jsonl --label-col label
```

## 5. Experiments

| Exp | Question | Where |
|---|---|---|
| E1 | Hallucination rate per category / query type | A ✔, B ✔ |
| E2 | Which H1–H7 types occur in which categories | B ✔ (LLM-judge types) |
| E3 | Cross-model comparison | B (one model so far) |
| E4 | Confidence vs correctness (over- and under-confidence) | B ✔ |
| E5 | Calibrated P(hallucination) | A ✔ |
| E6 | Ablation: query / response / signals / combined | A ✔ (query, response, combined) |

## 6. Repository layout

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
  api.py + dashboard.html FastAPI server + interactive dashboard;  assets/  University of Wyoming logos
scripts/
  02_halueval_category_analysis.py   Result A (pilot)
  03_analyze_study.py                E1–E6 on our own collected data
  04_study_figures.py                poster figures S1–S4 + poster_numbers.json
  05_export_annotation_sheet.py      annotation sheets for the two annotators
  06_agreement.py                    Cohen's κ + merge agreed human labels
data/queries/taxonomy_queries.jsonl  the 4,800-query dataset
data/annotations/                    manual labels for classifier validation
data/responses/, data/annotated/     Result B answers and judge labels (annotated.jsonl = 19 rows from an
                                     earlier stopped run, not used)
results/, figures/, models/          Result A outputs;  results/study/, figures/study/  Result B outputs
tests/test_pipeline.py               end-to-end smoke test with a fake LLM (no API key needed)
docs/meeting_shukla_action_items.md  advisor feedback that shaped the taxonomy
Makefile                             all commands (make test / pilot / collect / detect / analyze / figures / api)
```

## 7. Task ownership

Who led and supported each part of the project is listed in [`TASK_OWNERSHIP.md`](TASK_OWNERSHIP.md).

## 8. Data and credits

| Data | Source | License |
|---|---|---|
| `data/raw/general_data.json`, `data/raw/qa_data.json` | HaluEval, Li et al., EMNLP 2023 ([RUCAIBox/HaluEval](https://github.com/RUCAIBox/HaluEval)) | see the HaluEval repository |
| `data/raw/TruthfulQA.csv` | TruthfulQA, Lin et al., ACL 2022 ([sylinrl/TruthfulQA](https://github.com/sylinrl/TruthfulQA)) | see the TruthfulQA repository |
| `data/queries/`, `data/annotations/` | created for this project | MIT (this repository) |
| `data/responses/`, `data/annotated/` | answers from OpenAI gpt-4o-mini, labels from a gpt-4o judge | MIT (this repository) |

Methods build on FActScore (Min et al., EMNLP 2023), SelfCheckGPT (Manakul et al., EMNLP 2023) and
temperature/Platt calibration (Guo et al., ICML 2017). The University of Wyoming logo in
`src/hallutax/assets/` is a trademark of the University of Wyoming and is used only to identify this course
project; it is not covered by the MIT license.

## 9. License

Code and project-created data: [MIT](LICENSE). Third-party datasets keep their original licenses (section 8).

## 10. Citation

```bibtex
@misc{shrestha2026hallutax,
  title  = {Query-Based Taxonomy and Characterization of Hallucinations in Large Language Models},
  author = {Shrestha, Chetan and Karki, Saubhagya Jung},
  year   = {2026},
  note   = {Course project, Introduction to AI, University of Wyoming. Advisor: Diksha Shukla},
  url    = {https://github.com/chetanstha/Hallucination_taxo}
}
```
