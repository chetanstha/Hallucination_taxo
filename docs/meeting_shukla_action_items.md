# Meeting with Prof. Diksha Shukla: action items
(from the automatic transcript in meeting_shukla_transcript_auto.txt; spelling of names may be off)

1. Build a **taxonomy** with three levels: category → query type → example queries.
   About 10-15 categories, each with several query types (e.g. Information Retrieval → factual lookup,
   definitions, current information, explanation; Content Generation → creative, professional, brainstorming).
   -> done: 12 categories × 4 types (src/hallutax/taxonomy.py)
2. **About 100 example queries per query type** (≈4,000 in total). -> done: 4,800 (data/queries/)
3. Keep the hallucination detection as planned, but **evaluate per category / query type** and report
   category-wise results ("IR 90% fine, content generation 60% hallucinated"), not only the overall number.
   -> done on HaluEval (results/, figures/); full run on our own queries is ready (`make collect detect analyze`)
4. Logistic regression + sigmoid calibration for a 0-1 probability: approved.
5. Final report must show **task ownership**: who did what, who led each task. -> TASK_OWNERSHIP.md (edit it)
6. Presentation (first or second week of December) should show everything done; only minor fine-tuning of the report afterwards.
