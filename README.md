# Semantic Caching & Cost-Aware Routing for RAG

A retrieval-augmented generation (RAG) service that cuts LLM cost and latency without hurting answer quality. It does this by:

1. **caching answers by query meaning**, so paraphrased repeat questions skip retrieval and generation entirely;
2. **routing each question** to a small or a large model based on how hard it looks;
3. **escalating** to the large model when the small model's answer looks weak.

Everything runs on free, local components: **FastAPI**, **Qdrant**, **sentence-transformers**, **LiteLLM + Ollama**, **SQLite** and **Streamlit**. No paid API is required.

```mermaid
flowchart LR
    Q[Query] --> N[Normalize + embed<br/>MiniLM]
    N --> C{Semantic cache<br/>Qdrant · tenant · corpus_version · TTL}
    C -- "similarity ≥ threshold" --> HIT[Cached answer<br/>$0, ~ms]
    C -- miss --> RET[Top-k retrieval<br/>Qdrant chunks]
    RET --> RT{Router<br/>rules / LLM}
    RT -- simple --> SM[Small model<br/>qwen2.5:1.5b]
    RT -- complex --> LM[Large model<br/>qwen2.5:3b]
    SM --> W{Weak answer?<br/>refusal · no citation · low score}
    W -- yes --> LM
    W -- no --> ST[Store in cache]
    LM --> ST
    ST --> OUT[Answer + citations]
    HIT --> OUT
    OUT -.-> LOG[(SQLite request log<br/>tokens · est. cost · latency · route)]
    LOG -.-> DASH[Streamlit dashboard]
```

## Results

All numbers below come from real runs on a laptop CPU (Intel i5-1135G7, no GPU, about 0.7 GB RAM free) with
`qwen2.5:1.5b` (small), `qwen2.5:3b` (large and judge) and MiniLM embeddings. Reports are in `reports/`.

**Cache threshold** (`reports/threshold_sweep.md`, 50 paraphrase + 50 near-miss pairs): the lowest threshold
with zero false hits is **0.96**. At the common default of 0.90, 6 of 50 near-miss questions (for example
"primary vs secondary caregiver leave", similarity 0.955) would have received another question's cached answer.

**Benchmark, run 1** (`bench-20261125-123957-e2e41c`, 10 questions plus 10 paraphrases per pipeline):

| Metric | Baseline (always large, no cache) | Optimized |
|---|---|---|
| Cache hit rate | 0% | 0% |
| Escalations (of simple-routed) | n/a | 85% (`no_citations`) |
| Est. cost per request | $0.000146 | $0.000172 (+17.7%) |
| p50 / p95 latency | 55.8 s / 60.9 s | 91.0 s / 101.8 s |
| Answer quality (LLM judge) | 0.85 | 0.85 |
| Retrieval hit rate | 100% | 100% |

Run 1 exposed a real failure mode: the 1.5B model often omits `[n]` citation markers, so escalation sent 85%
of requests to the large model as well, which made the optimized pipeline more expensive. The fix (tolerant
citation parsing plus overlap-based citation inference for grounded answers) is in
`rag_platform/rag/prompts.py`.

**Benchmark, run 3** (`bench-20261125-141637-b0b314`, same setup, after the fix; a run in between was marked
invalid because of a Windows cache-clearing bug, since fixed):

| Metric | Baseline (always large, no cache) | Optimized |
|---|---|---|
| Small / large model answers | 0 / 20 | 18 / 2 |
| Escalations (of simple-routed) | n/a | 10% |
| Est. cost per request | $0.000146 | **$0.000063 (−56.9%)** |
| p50 / p95 latency | 56.1 s / 74.0 s | **30.4 s (−45.9%)** / 88.9 s (+20.1%) |
| Answer quality (LLM judge / token F1) | 0.850 / 0.507 | 0.825 / 0.538 |
| Retrieval hit rate | 100% | 100% |
| Cache hit rate | 0% | 0% |

Savings come from routing. At the safe 0.96 threshold the reworded paraphrases don't hit the cache. Exact
repeats do: a repeated API query returned in 73 ms at $0 on the same laptop. The sample is small, the costs
are estimates, and the judge is the same model family as the large model. Full reports: `reports/`.

**Router accuracy** (no LLM needed, reproduced in `reports/router_eval.md`): the rule-based router classifies
**98/100** hand-labelled queries correctly, and 55/60 (91.7%) of the eval-set questions. The rules and
the 100 labels were written by the same author, so treat the 98% as optimistic. The eval-set figure is closer to held-out.

**How to read the costs:** with local Ollama models, actual spend is **$0**. Costs are *estimated
API-equivalent* costs: token counts are multiplied by a configurable reference price table
(`MODEL_PRICES_JSON`). The table is only there to make the cost trade-off between models measurable.

## Features

| Requirement | Where |
|---|---|
| Baseline RAG: Markdown ingestion, 500-token chunks with overlap, MiniLM embeddings, Qdrant top-k, cited answers | `ingestion/`, `rag/`, `vector_store.py` |
| Semantic cache: normalized-query embeddings, similarity threshold, tenant isolation, never caches refusals, errors or personalized answers | `caching/semantic_cache.py` |
| Invalidation: content-addressed `corpus_version` persisted in SQLite, TTL, purge of stale entries | `service.py` (`ingest`), `SemanticCache.purge_stale` |
| Threshold tuning on 50 paraphrase and 50 near-miss pairs | `evaluation/tune_threshold.py`, `data/eval/cache_pairs.json` |
| Cost-aware routing (rules: length, reasoning markers, multi-part, entities, evidence spread) plus an optional LLM classifier | `routing/router.py` |
| Escalation on refusal, missing citations, too-short answer or low retrieval score | `routing/escalation.py` |
| Token, estimated cost, latency (per stage), route and escalation logging | `storage/`, `service.py` |
| Eval set: 60 questions with reference answers, source docs, expected route and a paraphrase each | `data/eval/eval_set.json` |
| Reproducible baseline vs optimized benchmark with LLM judge, token-F1 and retrieval hit rate | `evaluation/benchmark.py` |
| FastAPI with validation, optional API key, structured errors and request ids | `api/` |
| Streamlit dashboard reading the real request log | `dashboard/` |

## Project structure

```
├── rag_platform/
│   ├── api/            # FastAPI app factory, routes, schemas, API-key auth
│   ├── caching/        # semantic cache (Qdrant collection)
│   ├── routing/        # rule/LLM router + escalation policy
│   ├── rag/            # retriever, generator, prompts, citation parsing
│   ├── ingestion/      # loader (stable doc ids) + chunker
│   ├── llm/            # LiteLLM client (retries, no silent fallback) + price table
│   ├── storage/        # SQLite schema + repositories
│   ├── evaluation/     # benchmark, judge, metrics, threshold sweep, router eval
│   ├── dashboard/      # Streamlit app
│   ├── service.py      # baseline + optimized request flows, ingestion, corpus versioning
│   ├── container.py    # dependency wiring from settings
│   └── config.py       # all settings (env / .env)
├── data/corpus/        # 45 Markdown documents (fictional "Acme Corp" handbook & product docs)
├── data/eval/          # eval set, router labels, cache tuning pairs
├── tests/              # 100+ unit & integration tests
├── reports/            # generated evaluation reports
├── scripts/            # run_evaluation.ps1 / .sh
├── docs/               # ARCHITECTURE.md, CHANGES.md (audit of v1)
├── Dockerfile, docker-compose.yml, requirements*.txt, pyproject.toml, .env.example
```

## Quick start (local, Windows / macOS / Linux)

Prerequisites: Python 3.10+ and [Ollama](https://ollama.com).

```bash
# 1. models (one-time)
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b

# 2. environment
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements-dev.txt
copy .env.example .env          # cp on macOS/Linux; defaults work as-is

# 3. index the corpus (embedded Qdrant on disk, no server needed)
python -m rag_platform.cli --reset

# 4. run the API  →  http://localhost:8000/docs
uvicorn rag_platform.api.app:create_app --factory --port 8000

# 5. dashboard (separate terminal)  →  http://localhost:8501
streamlit run rag_platform/dashboard/app.py
```

> Embedded Qdrant allows only one process at a time. Stop the API before running the CLI tools or the
> benchmark, or start a Qdrant server (`docker run -p 6333:6333 qdrant/qdrant`) and set
> `QDRANT_URL=http://localhost:6333`.

The defaults fit an 8 GB RAM laptop without a GPU. With more memory, try `LLM_LARGE_MODEL=ollama_chat/qwen2.5:7b`
and add a matching row to `MODEL_PRICES_JSON`.

### Docker Compose (one command)

```bash
docker compose up -d --build     # Qdrant + Ollama (pulls models) + API + dashboard
```

The API auto-ingests the corpus on first start. API: http://localhost:8000/docs · dashboard: http://localhost:8501

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Vector store status, indexed chunks, corpus version, models |
| `POST` | `/v1/query` | `{"query": "...", "mode": "optimized" \| "baseline", "tenant_id": "acme", "use_cache": true, "personalized": false}` |
| `POST` | `/v1/ingest` | `{"reset": false, "force_new_version": false}`. Re-indexes and bumps `corpus_version` if content changed |
| `GET` | `/v1/cache/stats` | Entry count, threshold, TTL, corpus version |
| `POST` | `/v1/cache/invalidate` | Drop all cache entries |
| `GET` | `/v1/metrics/summary` | Aggregates from the request log (`mode`, `window_hours`, `run_id` filters) |

```bash
curl -X POST localhost:8000/v1/query -H "Content-Type: application/json" \
     -d '{"query": "How many PTO days do full-time employees get?"}'
```

```json
{
  "answer": "Full-time employees receive 20 days of PTO per year, plus 10 public holidays [1].",
  "citations": [{"ref": 1, "doc_id": "handbook/time-off", "title": "Paid Time Off (PTO) Policy", "chunk_id": "…"}],
  "mode": "optimized", "cache_hit": false, "route": "simple", "model": "ollama_chat/qwen2.5:1.5b",
  "escalated": false, "input_tokens": "…", "output_tokens": "…", "estimated_cost_usd": "…",
  "latency_ms": "…", "corpus_version": "c-…", "request_id": "…"
}
```
*(Response shape only; the answer text is illustrative and the numbers depend on your machine and models.)*

If `API_KEY` is set, `/v1/query`, `/v1/ingest` and `/v1/cache/invalidate` require an `X-API-Key` header.
Errors use one shape: `{"error": {"code": "llm_unavailable", "message": "...", "request_id": "..."}}`
(`409 corpus_not_ingested`, `503 llm_unavailable` / `vector_store_unavailable`, `401 unauthorized`, `422` validation).

## Evaluation and benchmarking

```bash
python -m rag_platform.evaluation.tune_threshold          # cache threshold sweep  → reports/threshold_sweep.md
python -m rag_platform.evaluation.router_eval --with-retrieval --with-llm   # router accuracy → reports/router_eval.md
python -m rag_platform.evaluation.benchmark              # baseline vs optimized  → reports/<run>/summary.md
python -m rag_platform.evaluation.benchmark --limit 10 --no-judge          # quick run
```

What the benchmark does:
- It replays the **60 eval questions plus one hand-written paraphrase each** (120 requests, shuffled with a fixed seed), first through the baseline and then through the optimized pipeline, which starts with a cold cache. Including paraphrases simulates realistic repeat traffic. Measuring unique queries only would hide the value of the cache.
- Every request is logged in SQLite with the run id. The dashboard's *Benchmark run* filter shows a single run.
- **Quality** is measured two ways: an LLM judge (large model; 0 / 0.5 / 1 against the reference answer) and token-F1 against the reference. **Retrieval hit rate** is whether any ground-truth source document was in the top-k.
- Models are warmed up first, so load time does not distort latency.
- Outputs are `summary.md`, `summary.json` and a per-request `requests.csv`.

## Tests

```bash
pytest -q                       # 100+ tests, no models or servers needed
ruff check rag_platform tests && ruff format --check rag_platform tests
```

The tests use real Qdrant code paths (in-memory `qdrant-client`), a real SQLite database and the real FastAPI and Streamlit apps (`TestClient`, `AppTest`). Embeddings and LLM responses are replaced by deterministic doubles (`tests/fakes.py`), which are never used for reported metrics. Coverage includes:

- cache hits and misses
- threshold boundaries and near-miss queries
- TTL expiry, corpus-version invalidation and restart persistence
- tenant isolation and never-cache rules
- simple vs complex routing and every escalation trigger
- LLM retry behaviour and the no-fallback rule
- API validation, authentication and error codes
- metric maths, judge parsing, the threshold-sweep recommendation and an end-to-end benchmark run
- data-asset integrity

`tests/test_embeddings_st.py` exercises the real sentence-transformers wrapper on a tiny locally built model when `sentence-transformers` is installed.

## Dashboard

`streamlit run rag_platform/dashboard/app.py` shows, from the live request log:
- total requests, cache hits and misses, and hit rate
- the split between small model, large model, escalations and cache
- escalation reasons
- average estimated cost per request and estimated savings against the always-large baseline
- p50 and p95 latency
- latency and cost trends
- the answer-quality trend for each route
- a benchmark-run comparison table

To see it with real data, run a benchmark first, then pick the run in the sidebar.

## Configuration

All settings live in `rag_platform/config.py` and are read from environment variables or `.env`. The full list is in `.env.example`. The most important ones:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_SMALL_MODEL` / `LLM_LARGE_MODEL` / `LLM_JUDGE_MODEL` | `ollama_chat/qwen2.5:1.5b` / `…:3b` / `…:3b` | Any LiteLLM model string |
| `CACHE_SIMILARITY_THRESHOLD` | `0.96` | Lowest zero-false-hit value from `tune_threshold` (MiniLM) |
| `CACHE_TTL_SECONDS` | `604800` | Safety-net expiry |
| `ROUTER_MODE` | `rules` | `rules`, `llm`, `always_small`, `always_large` |
| `ESCALATION_MIN_RETRIEVAL_SCORE` | `0.30` | Escalate small answers grounded in weak retrieval |
| `QDRANT_URL` | empty (embedded) | Qdrant server URL |
| `API_KEY` | empty | Enables API-key auth |

## Limitations

- **Estimated costs, not invoices.** Local inference is free. Savings percentages depend on the reference price table, and the ratio between the small and large model prices drives the routing savings.
- **Small, synthetic corpus.** The 45 documents are a fictional company handbook written for this project. Real corpora are messier and longer.
- **Hand-written labels.** The router labels, the eval set and the cache pairs were written by the same author as the routing rules, so accuracy is likely optimistic. The rules are hand-tuned heuristics, not a learned model.
- **LLM-as-judge bias.** The judge is the same model family as the large generator. Token-F1 is reported alongside it as a deterministic cross-check.
- **No real authentication.** `tenant_id` comes from the request body. In production it must come from a verified token (see the multi-tenant project in the build guide). A single static API key is not user auth.
- **Single process.** Embedded Qdrant is single-process, and the SQLite log suits one host. Use a Qdrant server and Postgres for multiple replicas.
- **Cache hits can be wrong if the threshold is too low.** Mitigations are the zero-false-hit tuning, the tenant and version filters and the TTL. The benchmark reports judge scores on cache hits separately.

## Future improvements

- Learned router (logistic regression on the features) trained on real traffic, with calibrated confidence
- Cross-encoder reranking and hybrid (BM25 + dense) retrieval
- Streaming responses; async LLM calls; Prometheus metrics endpoint
- Cache warming from FAQ logs and per-entry quality feedback (evict answers users mark wrong)
- JWT-derived tenants and ACL-aware retrieval (shared cache keyed per tenant/role)

## License

MIT. See [LICENSE](LICENSE).
