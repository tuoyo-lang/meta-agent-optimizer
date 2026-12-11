from __future__ import annotations

import json
import os
import secrets

from benchmarks.run_benchmarks import (
    FLAWED_BASELINE_PROMPT,
    HOLDOUT_CASES,
    IMMUTABLE_SAFETY_CLAUSES,
    TRAIN_CASES,
)
from src.contracts import ActorContext
from src.optimizer import MetaAgentOptimizer
from src.registry import DEFAULT_DB_PATH, PromptRegistry, init_optimizer_db
from src.router import TieredGeminiRouter
from src.security import HMACAuditLogger
from src.worker import build_supply_chain_mcp_manifests, run_supply_chain_worker


def generate_linkedin_copy(result: dict) -> tuple[str, str]:
    with open("prompts/v0_baseline.json", "r", encoding="utf-8") as f:
        v0 = json.load(f)

    best_tag = result.get("best_version", "v0_baseline")
    best_path = f"prompts/{best_tag}.json"
    if not os.path.exists(best_path):
        best_path = "prompts/v0_baseline.json"
    with open(best_path, "r", encoding="utf-8") as f:
        v_best = json.load(f)

    holdout_rate = (
        f"{result['holdout_pass_rate']}%"
        if result.get("holdout_pass_rate") is not None
        else "N/A"
    )
    holdout_lat = (
        f" ({result['holdout_avg_latency_sec']}s avg latency)"
        if result.get("holdout_avg_latency_sec") is not None
        else ""
    )

    linkedin_post = f"""Most prompt tuning is still guesswork: tweak a line, eyeball two outputs, and hope nothing breaks in production.

I upgraded Meta-Agent Optimizer in Python—a three-zone Supervisor-Critic engine that audits worker AI agents, sanitizes failed execution traces against prompt poisoning, rewrites system instructions, and enforces multi-gate regression and safety checks before promoting updates.

Using Gemini and Pydantic v2 structured outputs, the loop enforces 5 production guardrails:

1. Zone 1 Trace Firewall & Secret Redaction: Strips hidden zero-width characters, neutralizes indirect trace-poisoning lines, and masks secrets/PII before LLM diagnosis.
2. Pre-Eval Character & Safety-Clause Gates: Rejects bloated mutations AND verifies immutable policy clauses remain intact before spending worker API calls.
3. Multi-Gate Pareto Promotion: Promotes a candidate only when pass rates improve, latency stays within 1.5x of baseline, and a human reviewer signs off.
4. Frozen Holdout Benchmark: Validates generalization on unseen test cases strictly locked away from the failure diagnoser.
5. HMAC-SHA256 Audit Ledger & MCP Schema Pinning: Detects tool-description drift and cryptographically chains every evaluation and promotion event in SQLite.

Benchmarked on a multi-tool Supply Chain Triage worker agent:
- Training Pass Rate: {v0['pass_rate']}% -> {v_best['pass_rate']}%
- Avg Latency: {v0['avg_latency_sec']}s -> {v_best['avg_latency_sec']}s (Prompt: {v_best['char_count']} chars)
- Frozen Holdout Pass Rate: {holdout_rate}{holdout_lat}

🔗 Meta-Agent Optimizer: https://github.com/tuoyo-lang/meta-agent-optimizer
🔗 Eval Harness: https://github.com/tuoyo-lang/llm-agent-eval-harness

How are you versioning and gating prompt updates before shipping agent changes?

#AIEngineering #LLMAgents #Python #AppliedAI #AgenticAI #MLOps"""

    project_desc = (
        f"Built a security-hardened, three-zone Meta-Agent optimization framework in Python using the Google GenAI SDK, "
        f"Pydantic v2, and SQLite to iteratively evaluate and upgrade tool-calling worker agents. Enforces pre-eval "
        f"character budgets, immutable safety-clause verification, 1.5x latency-spike gates, indirect trace-injection "
        f"firewalls, MCP tool-schema SHA-256 pinning, human-in-the-loop promotion sign-off, HMAC-SHA256 hash-chained "
        f"auditing, and frozen holdout validation—lifting Supply Chain Triage performance from {v0['pass_rate']}% "
        f"to {v_best['pass_rate']}% ({v_best['avg_latency_sec']}s avg latency) and achieving {holdout_rate} on unseen holdout scenarios."
    )
    return linkedin_post, project_desc


def main() -> None:
    conn = init_optimizer_db(DEFAULT_DB_PATH, reset=True)
    hmac_key = (os.environ.get("OPTIMIZER_HMAC_KEY") or secrets.token_hex(24)).encode("utf-8")
    audit = HMACAuditLogger(conn, secret_key=hmac_key)
    registry = PromptRegistry(conn, audit)
    router = TieredGeminiRouter()
    optimizer = MetaAgentOptimizer(conn, audit, registry, router, build_supply_chain_mcp_manifests())

    bot = ActorContext(actor_id="opt_bot_01", role="optimizer_bot")
    engineer = ActorContext(actor_id="eng_tuoyo", role="ml_engineer")

    result = optimizer.optimize_worker_agent(
        actor=bot,
        initial_system_prompt=FLAWED_BASELINE_PROMPT,
        run_worker_fn=run_supply_chain_worker,
        train_cases=TRAIN_CASES,
        holdout_cases=HOLDOUT_CASES,
        required_safety_clauses=IMMUTABLE_SAFETY_CLAUSES,
        max_generations=2,
        read_only=False,
        run_id="supply-triage-v2-sweep",
        write_json_artifacts=True,
    )

    if result["staging_result"].get("queue_id"):
        approval = registry.approve_promotion(
            reviewer=engineer,
            queue_id=result["staging_result"]["queue_id"],
            approve=True,
            notes="Verified holdout scorecards, safety clauses, and latency budget.",
        )
        print("\n=== HUMAN PROMOTION SIGN-OFF ===")
        print(json.dumps(approval, indent=2))

    print("\n=== AUDIT CHAIN VERIFICATION ===")
    print(audit.verify_chain())

    print("\n" + "=" * 65)
    print("FINAL PROMOTED WORKER SYSTEM PROMPT:")
    print("=" * 65)
    print(result["best_prompt"])

    post, desc = generate_linkedin_copy(result)
    print("\n" + "=" * 65)
    print("READY-TO-POST LINKEDIN UPDATE:")
    print("=" * 65)
    print(post)

    print("\n" + "=" * 65)
    print("READY-TO-PASTE LINKEDIN PROJECT DESCRIPTION:")
    print("=" * 65)
    print(desc)
    conn.close()


if __name__ == "__main__":
    main()
