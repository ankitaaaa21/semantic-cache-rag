# Benchmark `bench-20261125-141637-b0b314`

- Questions: 10 (requests per mode: 20, paraphrases: True, seed 42)
- Small model: `ollama_chat/qwen2.5:1.5b` · Large model: `ollama_chat/qwen2.5:3b` · Judge: `ollama_chat/qwen2.5:3b`
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` · cache threshold 0.96 · router `rules`
- Costs are **estimated API-equivalent costs** from the configured price table. Actual spend with local Ollama models is $0.

| Metric | Baseline (always large, no cache) | Optimized (cache + routing) |
|---|---|---|
| Requests | 20 | 20 |
| Errors | 0 | 0 |
| Cache hit rate | 0.0% | 0.0% |
| Small-model answers | 0 | 18 |
| Large-model answers | 20 | 2 |
| Escalations (of simple-routed) | n/a | 10.0% |
| Total tokens | 19,004 | 20,874 |
| Est. total cost | $0.002923 | $0.001261 |
| Est. cost / request | $0.000146 | $0.000063 |
| Latency p50 | 56,071 ms | 30,361 ms |
| Latency p95 | 73,981 ms | 88,859 ms |
| Answer quality (LLM judge, 0-1) | 0.850 | 0.825 |
| Answer token-F1 vs reference | 0.507 | 0.538 |
| Retrieval hit rate (doc@k) | 100.0% | 100.0% |

| Comparison | Value |
|---|---|
| Estimated cost reduction | 56.9% |
| Token reduction | -9.8% |
| p50 latency change | -45.9% |
| p95 latency change | +20.1% |
| Quality delta (judge) | -0.025 |
| Quality delta (token-F1) | 0.031 |

Router accuracy vs eval-set labels (optimized, non-cached): 100.0%  
Judge score on cache hits: n/a  
Escalation reasons: {'low_retrieval_score': 1, 'no_citations': 1}
