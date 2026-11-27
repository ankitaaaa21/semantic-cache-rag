# Audit of the original implementation and what changed (v1 → v2)

## Bugs found in v1

| # | Problem | Effect | Fix in v2 |
|---|---|---|---|
| 1 | Cache point ids were `cache_<hex>` strings | Qdrant rejects non-UUID string ids; every store failed silently, so the cache never hit | UUID5 ids (`caching/semantic_cache.py`) |
| 2 | `CURRENT_CORPUS_VERSION` was an in-memory global | Reset to `v1` on every restart; invalidation not durable | Content-addressed version persisted in SQLite (`service.py`) |
| 3 | Document ids were random UUIDs per ingest; eval set had empty `source_doc_ids` | Retrieval hit rate was always 0 | Path-based stable doc ids; eval set references them; integrity test |
| 4 | `call_llm` walked a fallback chain across all configured models | A failing small model silently answered with the large one; route/cost/escalation stats wrong | Bounded retries on the same model, then a typed error |
| 5 | LLM router prompt used `str.format` on text containing JSON braces | `KeyError` every time; always fell back to rules | Fixed prompt; robust parsing; fallback is labelled |
| 6 | Citations required the model to echo 36-char UUIDs | Small models rarely did; nearly every small answer escalated | Numbered `[n]` citations mapped back to chunks |
| 7 | `eval/run_eval.py` imported non-existent modules, called `db.execute` (absent) and a non-existent score field | Evaluation could not run | New `evaluation/` package with benchmark, judge, metrics |
| 8 | Dashboard sections for projects 2/3/4 that do not exist; `core/__init__.py` duplicated `types.py` | Dead code, confusing structure | Removed; dashboard focused on Project 1 metrics |
| 9 | Defaults required paid/keyed providers (OpenAI/Groq/Gemini) | Not runnable for free | Ollama via LiteLLM by default; all models configurable |
| 10 | A real API key in `.env` | Secret exposure risk | `.env` git-ignored, `.env.example` has no secrets (rotate the old key) |
| 11 | Budget guard used a fixed $0.01 estimate per request against estimated prices | Meaningless with free local models | Removed; estimated cost is reported, not enforced |
| 12 | 10 in-code documents, 15 eval questions, no tests | Not enough for credible numbers | 45-document corpus, 60 questions + 60 paraphrases, 100 router labels, 50+50 cache pairs, 100+ tests |

## Kept from v1

- Overall design: Qdrant cache collection, two-tier router, escalation, SQLite telemetry.
- The paragraph-first chunker idea (rewritten with exact size and overlap guarantees).
- The 50 paraphrase pairs used for threshold tuning (now in `data/eval/cache_pairs.json`).
- The Acme corpus facts, expanded from 10 to 45 documents.

## Removed dependencies

`scipy`, `scikit-learn`, `apscheduler`, `tabulate`, `rich`, `PyYAML`, `python-multipart`, `python-dotenv`
were unused or replaced.

## Found by running on the target Windows laptop (v2.1)

| Problem | Effect | Fix |
|---|---|---|
| `API_KEY=` (empty) in `.env` was read as "require an empty key" | Every query returned 401 | Blank secrets are treated as unset (`config.py`), with tests |
| Embedded Qdrant on Windows cannot always delete a collection's open files | "Cleared" cache and "reset" index kept their old points; one benchmark run was contaminated and marked invalid | `recreate_collection` deletes leftover points explicitly and verifies the collection is empty; the benchmark refuses to run if the cache isn't empty |
| `qwen2.5:1.5b` often omits `[n]` citation markers | 85% of small-model answers escalated, so the optimized pipeline cost more than the baseline (benchmark run 1) | Tolerant citation parsing (`[1, 2]`, `[Passage 1]`) plus overlap-based citation inference for grounded answers (flagged `inferred`); escalations log the small model's answer |
| Default large model 7B and threshold 0.90 | 7B doesn't fit 8 GB RAM; 0.90 produced 6/50 false cache hits | Defaults changed to `qwen2.5:3b` and the tuned threshold 0.96 |
