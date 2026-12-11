# Meta-Agent Optimizer

[![Meta-Agent Optimizer Security CI](https://github.com/tuoyo-lang/meta-agent-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/tuoyo-lang/meta-agent-optimizer/actions/workflows/ci.yml)

A three-zone, security-hardened **Supervisor-Critic & Prompt Evolution Engine** in Python that evaluates worker AI agents, sanitizes failed execution traces against indirect prompt poisoning, synthesizes upgraded system instructions, and enforces multi-gate Pareto, safety-clause, and frozen-holdout checks before human-approved promotion.

## Three-Zone Architecture & Security Controls

1. **Zone 1 — Trace Firewall, Secret Redaction & Holdout Lock (`src/security.py`):** Strips zero-width characters, neutralizes indirect trace injections, masks secrets/PII prior to LLM routing, pins worker tool-schema SHA-256 hashes (`src/worker.py`), and prevents holdout traces from entering failure diagnosis.
2. **Zone 2 — Tiered Supervisor-Critic Rewriter (`src/router.py`, `src/optimizer.py`):** Routes failure diagnosis and structured prompt upgrades (`FailureDiagnosis`, `PromptUpgrade`) with exponential 503/429 backoff, pre-eval character budgets, and immutable safety-clause verification.
3. **Zone 3 — Versioned Artifacts, Checkpointing & Human Approval Gate (`src/registry.py`):** Saves immutable JSON artifacts (`prompts/v0_baseline.json` -> `v1_promoted.json`), persists SQLite checkpoints (`data/optimizer.db`), enforces `read`/`write`/`destructive` RBAC gates, and verifies every audit record via HMAC-SHA256 hash chaining.

## Quickstart

```bash
git clone https://github.com/tuoyo-lang/meta-agent-optimizer.git
cd meta-agent-optimizer
pip install -r requirements.txt
export GEMINI_API_KEY="your-gemini-api-key"
python main.py
python -m pytest -v
python benchmarks/run_benchmarks.py
```
