# Semantic-cache threshold sweep

Embedding model: `sentence-transformers/all-MiniLM-L6-v2` · 50 paraphrase pairs · 50 near-miss pairs

| Threshold | Paraphrase recall | False hits (near-miss) |
|---|---|---|
| 0.80 | 6/50 (12%) | 19/50 |
| 0.81 | 6/50 (12%) | 18/50 |
| 0.82 | 6/50 (12%) | 17/50 |
| 0.83 | 5/50 (10%) | 15/50 |
| 0.84 | 3/50 (6%) | 15/50 |
| 0.85 | 3/50 (6%) | 12/50 |
| 0.86 | 3/50 (6%) | 11/50 |
| 0.87 | 3/50 (6%) | 10/50 |
| 0.88 | 3/50 (6%) | 10/50 |
| 0.89 | 2/50 (4%) | 8/50 |
| 0.90 | 2/50 (4%) | 6/50 |
| 0.91 | 1/50 (2%) | 5/50 |
| 0.92 | 1/50 (2%) | 5/50 |
| 0.93 | 1/50 (2%) | 5/50 |
| 0.94 | 0/50 (0%) | 2/50 |
| 0.95 | 0/50 (0%) | 1/50 |
| 0.96 | 0/50 (0%) | 0/50 **← recommended** |
| 0.97 | 0/50 (0%) | 0/50 |
| 0.98 | 0/50 (0%) | 0/50 |
| 0.99 | 0/50 (0%) | 0/50 |

Highest near-miss similarity: 0.955 for ('How long is primary caregiver parental leave?', 'How long is secondary caregiver parental leave?')
Recommended CACHE_SIMILARITY_THRESHOLD: 0.96
