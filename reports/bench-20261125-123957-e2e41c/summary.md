# Benchmark `bench-20261125-123957-e2e41c`

- Questions: 10 (requests per mode: 20, paraphrases: True, seed 42)
- Small model: `ollama_chat/qwen2.5:1.5b` · Large model: `ollama_chat/qwen2.5:3b` · Judge: `ollama_chat/qwen2.5:3b`
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` · cache threshold 0.96 · router `rules`
- Costs are **estimated API-equivalent costs** from the configured price table. Actual spend with local Ollama models is $0.

| Metric | Baseline (always large, no cache) | Optimized (cache + routing) |
|---|---|---|
| Requests | 20 | 20 |
| Errors | 0 | 0 |
| Cache hit rate | 0.0% | 0.0% |
| Small-model answers | 0 | 3 |
| Large-model answers | 20 | 17 |
| Escalations (of simple-routed) | n/a | 85.0% |
| Total tokens | 19,004 | 35,048 |
| Est. total cost | $0.002923 | $0.003441 |
| Est. cost / request | $0.000146 | $0.000172 |
| Latency p50 | 55,842 ms | 90,953 ms |
| Latency p95 | 60,949 ms | 101,783 ms |
| Answer quality (LLM judge, 0-1) | 0.850 | 0.850 |
| Answer token-F1 vs reference | 0.507 | 0.516 |
| Retrieval hit rate (doc@k) | 100.0% | 100.0% |

| Comparison | Value |
|---|---|
| Estimated cost reduction | -17.7% |
| Token reduction | -84.4% |
| p50 latency change | +62.9% |
| p95 latency change | +67.0% |
| Quality delta (judge) | 0.000 |
| Quality delta (token-F1) | 0.009 |

Router accuracy vs eval-set labels (optimized, non-cached): 100.0%  
Judge score on cache hits: n/a  
Escalation reasons: {'no_citations': 17}
