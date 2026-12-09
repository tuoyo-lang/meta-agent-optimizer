# Meta-Agent Optimizer

A closed-loop **Supervisor-Critic & Prompt Evolution Engine** in Python that evaluates worker AI agents, diagnoses failed execution traces, synthesizes improved system instructions, and enforces multi-gate regression and holdout checks before promoting updates.

## Architecture & Optimization Loop

1. **Baseline Evaluation (`Generation 0`):** Runs a configurable worker agent against a deterministic training benchmark, establishing baseline pass rate, average latency ceiling, and a per-case scorecard (`prompts/v0_baseline.json`).
2. **Failure Diagnosis (`diagnose_agent_failures`):** Audits failed training traces (`tools_called`, `response_preview`, and assertion errors) alongside the worker's current system prompt to identify root causes.
3. **Structured Prompt Mutation (`generate_prompt_upgrade`):** Rewrites the worker's system prompt using Pydantic structured outputs (`PromptUpgrade`) with an explicit changelog while targeting the configured character budget.
4. **Multi-Gate Promotion & Holdout Validation:** Enforces character-length, pass-rate, and latency gates before promoting any candidate prompt, writes immutable versioned artifacts (`prompts/v1_promoted.json`), and validates generalization on a frozen holdout suite.

```text
Initial Worker Prompt + Train Cases
   │
   ▼
[Generation 0: Baseline Eval] ──► Save prompts/v0_baseline.json (with per-case scorecard)
   │
   ▼
[Failure Diagnosis] ◄── Failed Train Traces (Holdout Cases Never Exposed)
   │
   ▼
[Prompt Mutation] ──► Candidate Prompt + Changelog
   │
   ├── Gate 1: len(prompt) <= max_prompt_chars ──► [Fail] Reject before spending worker tokens
   │
   ▼
[Candidate Evaluation on Train Cases]
   │
   ├── Gate 2: candidate_pass_rate > best_pass_rate
   └── Gate 3: candidate_avg_latency <= baseline_avg_latency * max_latency_multiplier
         │
         ├── [Pass All Gates] ──► Promote & Save prompts/v{gen}_promoted.json
         └── [Fail Any Gate]  ──► Reject & Roll Back
   │
   ▼
[Frozen Holdout Validation] ──► Unseen Generalization Score
```

---

## Built-In Guardrails

* **Frozen Holdout Benchmarks:** Validation cases (`holdout_cases`) are strictly isolated from `diagnose_agent_failures`, preventing the Meta-Agent from overfitting to test assertions.
* **Hard Character Limit Gate (`max_prompt_chars`):** Enforces a strict character cap (default `1500` chars) prior to candidate evaluation so bloated prompts are rejected before consuming worker API calls.
* **Latency Spike Rejection (`max_latency_multiplier`):** Computes a latency ceiling from Generation 0 (`baseline_latency * max_latency_multiplier`, default `1.5x`) and automatically rolls back any candidate mutation that degrades response speed.
* **Immutable Versioned Artifacts & Per-Case Scorecards:** Every accepted generation writes a self-contained JSON artifact (`prompts/v0_baseline.json`, `prompts/v1_promoted.json`) storing `pass_rate`, `avg_latency_sec`, `char_count`, `changelog`, `system_prompt`, and a full per-case `scorecard`.
* **Bounded Generations & Retry Resilience:** Caps optimization loops via `max_generations` and wraps Gemini API calls in exponential backoff retries (`call_gemini_with_retry`) to handle transient `503 UNAVAILABLE` spikes.

---

## Repository Structure

| File / Folder | Description |
| :--- | :--- |
| `meta_optimizer.py` | Core Meta-Agent engine: retry wrapper, Pydantic schemas, failure diagnosis, prompt mutation, multi-gate regression checks, and artifact persistence. |
| `prompts/` | Versioned JSON artifacts (`v0_baseline.json`, `v1_promoted.json`) recording metrics, changelogs, per-case scorecards, and promoted system instructions. |
| `requirements.txt` | Python dependencies (`google-genai`, `pydantic`). |
| `.gitignore` | Excludes cache files, `.env` secrets, and temporary CSV outputs. |
| `README.md` | Architecture overview, guardrails, and usage documentation. |

---

## Quickstart

### 1. Clone & Install
```bash
git clone [https://github.com/tuoyo-lang/meta-agent-optimizer.git](https://github.com/tuoyo-lang/meta-agent-optimizer.git)
cd meta-agent-optimizer
pip install -r requirements.txt
export GEMINI_API_KEY="your-gemini-api-key"
```

### 2. Run Optimization
```python
from meta_optimizer import optimize_worker_agent

result = optimize_worker_agent(
    initial_system_prompt="You are a supply chain assistant...",
    run_worker_fn=my_worker_agent,
    train_cases=TRAIN_CASES,
    holdout_cases=HOLDOUT_CASES,
    max_generations=2,
    max_prompt_chars=1500,
    max_latency_multiplier=1.5,
)

print(f"Train Pass Rate: {result['final_train_pass_rate']}%")
print(f"Holdout Pass Rate: {result['holdout_pass_rate']}%")
```

---

## Versioned Prompt Artifact Format (`prompts/v1_promoted.json`)

```json
{
  "version": "v1_promoted",
  "pass_rate": 100.0,
  "avg_latency_sec": 2.41,
  "char_count": 642,
  "changelog": [
    "Added strict read-only guardrail prohibiting escalation emails during audit requests.",
    "Mandated explicit inclusion of supplier and shipment IDs in final responses."
  ],
  "scorecard": [
    {
      "case_id": "TRAIN-01_ReadOnly_Audit",
      "status": "PASS",
      "latency_sec": 2.35,
      "tools_called": ["get_delayed_shipments", "query_backup_suppliers"],
      "errors": null
    }
  ],
  "system_prompt": "..."
}
```
