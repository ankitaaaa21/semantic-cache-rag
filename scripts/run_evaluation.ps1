# Runs the full evaluation suite on Windows (PowerShell). Requires Ollama running locally
# with the models from .env pulled, e.g.:  ollama pull qwen2.5:1.5b ; ollama pull qwen2.5:7b
# Usage:  .\scripts\run_evaluation.ps1            (full run)
#         .\scripts\run_evaluation.ps1 -Limit 10  (quick run)
param([int]$Limit = 0, [switch]$NoJudge)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

python -m rag_platform.evaluation.tune_threshold
python -m rag_platform.evaluation.router_eval --with-retrieval --with-llm

$benchArgs = @()
if ($Limit -gt 0) { $benchArgs += @("--limit", "$Limit") }
if ($NoJudge) { $benchArgs += "--no-judge" }
python -m rag_platform.evaluation.benchmark @benchArgs
