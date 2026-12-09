PY=PYTHONPATH=src python
queries:      ## 4,800-query taxonomy dataset (12 categories x 4 types x 100)
	$(PY) -m hallutax.query_gen.generate --per-type 100 --out data/queries/taxonomy_queries.jsonl
pilot:        ## real results on HaluEval (4,507 human-labelled ChatGPT answers) + figures
	$(PY) scripts/02_halueval_category_analysis.py
collect:      ## collect answers + confidence from LLMs (set API keys first)
	$(PY) -m hallutax.collect --models groq:llama-3.1-8b-instant gemini:gemini-1.5-flash --limit-per-type 25
detect:       ## claims -> evidence -> similarity/NLI/judge -> labels + H1-H7
	$(PY) -m hallutax.detect --judge openai:gpt-4o-mini
annotate:     ## sheets for the two human annotators
	$(PY) scripts/05_export_annotation_sheet.py --k 5
analyze:      ## E1-E6 on the collected study data
	$(PY) scripts/03_analyze_study.py
api:          ## FastAPI + dashboard at http://127.0.0.1:8000
	uvicorn hallutax.api:app --reload --app-dir src
test:
	$(PY) -m pytest -q tests
