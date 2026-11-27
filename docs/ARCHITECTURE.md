# Architecture

## Layers

| Layer | Modules | Responsibility |
|---|---|---|
| API | `api/app.py`, `api/routes.py`, `api/schemas.py`, `api/security.py` | HTTP, validation, auth, error mapping. No business logic. |
| Service | `service.py` | Ingestion, corpus versioning, baseline and optimized request flows, request logging. |
| Project 1 components | `caching/semantic_cache.py`, `routing/router.py`, `routing/escalation.py` | Semantic cache, route classifier, weak-answer detection. |
| RAG primitives | `rag/pipeline.py`, `rag/prompts.py`, `ingestion/*` | Load → chunk → embed → retrieve → generate with numbered citations. |
| Infrastructure | `embeddings.py`, `vector_store.py`, `llm/client.py`, `llm/pricing.py`, `storage/*` | sentence-transformers, Qdrant, LiteLLM/Ollama, price table, SQLite. |
| Composition | `container.py`, `config.py`, `logging_config.py` | Wiring from environment settings; dependency injection for tests. |
| Evaluation | `evaluation/*` | Benchmark, LLM judge, metrics, threshold sweep, router accuracy. |
| UI | `dashboard/*` | Streamlit over the SQLite request log. |

## Optimized request flow

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant S as RAGService
    participant E as Embedder
    participant SC as SemanticCache (Qdrant)
    participant V as Chunks (Qdrant)
    participant R as Router
    participant L as LiteLLM → Ollama
    participant DB as SQLite

    C->>A: POST /v1/query
    A->>S: answer(query, tenant)
    S->>E: embed(normalize(query))
    S->>SC: nearest(vec, tenant, corpus_version, created_at ≥ now−TTL)
    alt similarity ≥ threshold
        SC-->>S: cached answer + citations
    else miss
        S->>V: top-k search(vec)
        S->>R: decide(query, retrieval scores)
        R-->>S: simple | complex
        S->>L: generate(small or large)
        opt simple and weak answer (refusal / no citation / low score)
            S->>L: generate(large)  [escalation]
        end
        S->>SC: store(vec, answer) if cacheable
    end
    S->>DB: log request (tokens, est. cost, latency, route, cache, escalation)
    S-->>A: QueryResult
    A-->>C: JSON response
```

## Key design decisions

- **Content-addressed corpus version.** `corpus_version = hash(doc ids + content hashes + chunking + embedding model)`,
  persisted in SQLite. Re-ingesting identical documents keeps the cache valid; any change produces a new version,
  old entries stop matching immediately and are purged. TTL is the second safety net.
- **Deterministic ids.** Chunk ids are UUID5(doc_id, index) and cache ids are UUID5(tenant, version, normalized
  query), so upserts are idempotent and repeated questions overwrite instead of duplicating.
- **Tenant-scoped cache, never-cache rules.** Lookups filter by tenant. Empty answers, refusals, answers without
  citations, errors and requests flagged `personalized` are never cached.
- **No silent model fallback.** A failing model raises `LLMUnavailableError` (HTTP 503) after bounded retries,
  so routing, cost and quality numbers always describe the model that actually answered.
- **Short citation markers.** Context passages are numbered `[1]..[k]`; small models cite reliably, and citations
  map back to chunk and document ids.
- **Counterfactual cost.** Every optimized request logs what the always-large baseline would have cost
  (cache hits inherit the original generation's large-model cost), so the dashboard can estimate savings on
  live traffic. Benchmarks measure the real difference by running both pipelines.
- **Embedded or server Qdrant.** Empty `QDRANT_URL` uses on-disk embedded mode for zero-infrastructure local runs;
  Docker Compose uses the Qdrant server.
