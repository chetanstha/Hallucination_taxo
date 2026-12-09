.PHONY: queries pilot collect detect annotate analyze figures api test
PY=PYTHONPATH=src python
# labels behind results/study (gpt-4o judge, no retrieval)
STUDY_ANN=data/annotated/annotated_judge_only.jsonl
queries:      ## 4,800-query taxonomy dataset (12 categories x 4 types x 100)
	$(PY) -m hallutax.query_gen.generate --per-type 100 --out data/queries/taxonomy_queries.jsonl
pilot:        ## real results on HaluEval (4,507 human-labelled ChatGPT answers) + figures
	$(PY) scripts/02_halueval_category_analysis.py
collect:      ## answers + confidence from gpt-4o-mini, 25 queries/type = 1,200 (needs OPENAI_API_KEY; resumable)
	$(PY) -m hallutax.collect --models openai:gpt-4o-mini --limit-per-type 25 --samples 1 --workers 8
detect:       ## gpt-4o judge -> auto_label + H1-H7 (no Wikipedia retrieval: it is rate-limited; resumable)
	$(PY) -m hallutax.detect --judge openai:gpt-4o --no-nli --no-retrieval --workers 8 --out $(STUDY_ANN)
annotate:     ## sheets for the two human annotators
	$(PY) scripts/05_export_annotation_sheet.py --k 5
analyze:      ## E1-E6 on the collected study data
	$(PY) scripts/03_analyze_study.py --annotated $(STUDY_ANN) --label-col auto_label
figures:      ## poster figures S1-S4 + results/study/poster_numbers.json from our own study data
	$(PY) scripts/04_study_figures.py --annotated $(STUDY_ANN) --label-col auto_label
api:          ## FastAPI + dashboard at http://127.0.0.1:8000
	python -m uvicorn hallutax.api:app --reload --app-dir src
test:
	$(PY) -m pytest -q tests
