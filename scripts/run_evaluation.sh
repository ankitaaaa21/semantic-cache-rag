#!/usr/bin/env bash
# Runs the full evaluation suite. Requires Ollama with the configured models pulled.
# Usage: scripts/run_evaluation.sh [extra benchmark args, e.g. --limit 10 --no-judge]
set -euo pipefail
cd "$(dirname "$0")/.."
python -m rag_platform.evaluation.tune_threshold
python -m rag_platform.evaluation.router_eval --with-retrieval --with-llm
python -m rag_platform.evaluation.benchmark "$@"
