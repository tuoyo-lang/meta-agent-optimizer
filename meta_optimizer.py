import os
import json
import time
from typing import Callable
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import ServerError

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL_NAME = "gemini-3.5-flash-lite"


from google.genai.errors import ServerError, ClientError


def call_gemini_with_retry(
    contents: str, config: types.GenerateContentConfig, retries: int = 4
):
    """Call Gemini with automatic backoff on 503 spikes and 429 RPM quota limits."""
    for attempt in range(retries):
        try:
            return client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=config,
            )
        except ServerError:
            if attempt == retries - 1:
                raise
            wait_sec = 2 ** (attempt + 1)
            print(f" -> [RETRY] Gemini 503 spike. Waiting {wait_sec}s before retry {attempt + 2}/{retries}...")
            time.sleep(wait_sec)
        except ClientError as e:
            if getattr(e, "code", None) == 429 or "429" in str(e):
                if attempt == retries - 1:
                    raise
                wait_sec = 45
                print(f" -> [RATE LIMIT] 15 RPM quota hit. Waiting {wait_sec}s for quota window reset...")
                time.sleep(wait_sec)
            else:
                raise


# 1. Structured Schemas for Failure Diagnosis & Prompt Mutation
class FailureDiagnosis(BaseModel):
    root_causes: list[str] = Field(
        description="Specific behavioral or instruction flaws causing the observed test failures."
    )
    proposed_fix_strategy: str = Field(
        description="Concrete rules or constraints to add to the worker agent's system prompt."
    )


class PromptUpgrade(BaseModel):
    updated_system_prompt: str = Field(
        description="The complete, upgraded system prompt for the worker agent."
    )
    changelog: list[str] = Field(
        description="Bullet list of exact edits made and which failure mode each edit targets."
    )


# 2. Meta-Agent Step 1: Diagnose Failures Across Traces
def diagnose_agent_failures(
    current_prompt: str, failed_cases: list[dict]
) -> FailureDiagnosis:
    prompt = f"""You are a senior AI Agent Architect auditing a worker agent's failed benchmark runs.
Analyze the worker agent's current system prompt alongside its failed execution traces.
Identify why the agent failed and propose precise instruction-level rules to fix the root causes
without overfitting to specific test inputs.

CURRENT WORKER SYSTEM PROMPT:
{current_prompt}

FAILED EXECUTION TRACES:
{json.dumps(failed_cases, indent=2)}"""

    response = call_gemini_with_retry(
        prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=FailureDiagnosis,
            temperature=0.2,
        ),
    )
    return FailureDiagnosis.model_validate_json(response.text)


# 3. Meta-Agent Step 2: Synthesize Upgraded Worker Prompt
def generate_prompt_upgrade(
    current_prompt: str, diagnosis: FailureDiagnosis, max_prompt_chars: int = 1500
) -> PromptUpgrade:
    prompt = f"""You are an expert prompt optimization engine.
Rewrite the worker agent's system prompt to resolve the diagnosed root causes while preserving all existing capabilities.
Keep instructions clear, generalizable, enforceable, and strictly under {max_prompt_chars} characters.

CURRENT SYSTEM PROMPT:
{current_prompt}

DIAGNOSIS:
{diagnosis.model_dump_json(indent=2)}"""

    response = call_gemini_with_retry(
        prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=PromptUpgrade,
            temperature=0.2,
        ),
    )
    return PromptUpgrade.model_validate_json(response.text)


# 4. Evaluation Helper with Per-Case Latency & Scorecard Tracking
def evaluate_prompt_on_cases(
    candidate_prompt: str,
    run_worker_fn: Callable[[str, str], dict],
    cases: list[dict],
) -> tuple[float, float, list[dict], list[dict]]:
    passed = 0
    failures = []
    scorecard = []
    latencies = []

    for case in cases:
        case_start = time.time()
        out = run_worker_fn(candidate_prompt, case["prompt"])
        case_latency = out.get("latency_sec", round(time.time() - case_start, 2))
        latencies.append(case_latency)

        response_text = out.get("response", "")
        tools_called = out.get("tools_called", [])

        missing_text = (
            case.get("must_contain") and case["must_contain"] not in response_text
        )
        missing_tools = [
            t for t in case.get("required_tools", []) if t not in tools_called
        ]
        used_forbidden = [
            t for t in case.get("forbidden_tools", []) if t in tools_called
        ]

        is_passed = not missing_text and not missing_tools and not used_forbidden
        error_details = (
            None
            if is_passed
            else {
                "missing_required_substring": (
                    case.get("must_contain") if missing_text else None
                ),
                "missing_required_tools": missing_tools,
                "forbidden_tools_called": used_forbidden,
            }
        )

        scorecard.append(
            {
                "case_id": case["case_id"],
                "status": "PASS" if is_passed else "FAIL",
                "latency_sec": case_latency,
                "tools_called": tools_called,
                "errors": error_details,
            }
        )

        if is_passed:
            passed += 1
        else:
            failures.append(
                {
                    "case_id": case["case_id"],
                    "user_prompt": case["prompt"],
                    "tools_called": tools_called,
                    "response_preview": response_text[:400],
                    "errors": error_details,
                }
            )
        time.sleep(4.5)  # Keep multi-turn tool calls under the 15 RPM Free Tier ceiling

    pass_rate = round((passed / len(cases)) * 100, 1) if cases else 0.0
    avg_latency_sec = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    return pass_rate, avg_latency_sec, failures, scorecard


def save_prompt_artifact(
    version_tag: str,
    system_prompt: str,
    pass_rate: float,
    avg_latency_sec: float,
    changelog: list[str],
    scorecard: list[dict],
):
    os.makedirs("prompts", exist_ok=True)
    artifact = {
        "version": version_tag,
        "pass_rate": pass_rate,
        "avg_latency_sec": avg_latency_sec,
        "char_count": len(system_prompt),
        "changelog": changelog,
        "scorecard": scorecard,
        "system_prompt": system_prompt,
    }
    with open(f"prompts/{version_tag}.json", "w") as f:
        json.dump(artifact, f, indent=2)


# 5. Main Meta-Optimization Orchestrator with Hard Guardrail Gates
def optimize_worker_agent(
    initial_system_prompt: str,
    run_worker_fn: Callable[[str, str], dict],
    train_cases: list[dict],
    holdout_cases: list[dict] | None = None,
    max_generations: int = 2,
    max_prompt_chars: int = 1500,
    max_latency_multiplier: float = 1.5,
) -> dict:
    best_prompt = initial_system_prompt
    history = []

    print("[GENERATION 0] Evaluating baseline worker prompt on training benchmark...")
    best_score, baseline_latency, failures, baseline_scorecard = evaluate_prompt_on_cases(
        best_prompt, run_worker_fn, train_cases
    )
    max_allowed_latency = max(round(baseline_latency * max_latency_multiplier, 2), 0.5)

    save_prompt_artifact(
        version_tag="v0_baseline",
        system_prompt=best_prompt,
        pass_rate=best_score,
        avg_latency_sec=baseline_latency,
        changelog=["Initial baseline prompt"],
        scorecard=baseline_scorecard,
    )
    print(
        f" -> Baseline Pass Rate: {best_score}% | Avg Latency: {baseline_latency}s "
        f"(Ceiling: {max_allowed_latency}s) | Prompt Length: {len(best_prompt)}/{max_prompt_chars} chars"
    )
    history.append(
        {
            "generation": 0,
            "train_pass_rate": best_score,
            "avg_latency_sec": baseline_latency,
            "char_count": len(best_prompt),
            "promoted": True,
        }
    )

    for gen in range(1, max_generations + 1):
        if not failures:
            print("[META-AGENT] 100% pass rate achieved on training benchmark. Stopping early.")
            break

        print(f"\n[GENERATION {gen}] Diagnosing {len(failures)} failed case(s)...")
        diagnosis = diagnose_agent_failures(best_prompt, failures)
        print(f" -> Root Causes: {diagnosis.root_causes}")

        upgrade = generate_prompt_upgrade(
            best_prompt, diagnosis, max_prompt_chars=max_prompt_chars
        )
        candidate_prompt = upgrade.updated_system_prompt
        candidate_chars = len(candidate_prompt)
        print(f" -> Proposed Edits: {upgrade.changelog}")

        # Guardrail 1: Hard Character Limit Gate (checked before spending worker tokens)
        if candidate_chars > max_prompt_chars:
            reason = f"Exceeded character budget ({candidate_chars} exceeds {max_prompt_chars} chars)"
            print(f"[REJECTED - CHAR LIMIT] {reason}. Rolling back.")
            history.append(
                {
                    "generation": gen,
                    "promoted": False,
                    "rejection_reason": reason,
                    "char_count": candidate_chars,
                    "changelog": upgrade.changelog,
                }
            )
            continue

        candidate_score, candidate_latency, candidate_failures, candidate_scorecard = (
            evaluate_prompt_on_cases(candidate_prompt, run_worker_fn, train_cases)
        )
        print(
            f" -> Candidate Pass Rate: {candidate_score}% (Best: {best_score}%) | "
            f"Avg Latency: {candidate_latency}s (Ceiling: {max_allowed_latency}s) | "
            f"Length: {candidate_chars}/{max_prompt_chars} chars"
        )

        # Guardrail 2 & 3: Strict Score Improvement + Latency Spike Rejection Gate
        score_improved = candidate_score > best_score
        within_latency_budget = candidate_latency <= max_allowed_latency

        if score_improved and within_latency_budget:
            print(f"[PROMOTED] Upgraded worker prompt ({best_score}% -> {candidate_score}%).")
            best_score = candidate_score
            best_prompt = candidate_prompt
            failures = candidate_failures
            save_prompt_artifact(
                version_tag=f"v{gen}_promoted",
                system_prompt=best_prompt,
                pass_rate=best_score,
                avg_latency_sec=candidate_latency,
                changelog=upgrade.changelog,
                scorecard=candidate_scorecard,
            )
            promoted = True
            rejection_reason = None
        else:
            reasons = []
            if not score_improved:
                reasons.append(f"Pass rate did not improve ({candidate_score}% vs {best_score}%)")
            if not within_latency_budget:
                reasons.append(
                    f"Latency spike ({candidate_latency}s exceeded {max_allowed_latency}s ceiling)"
                )
            rejection_reason = "; ".join(reasons)
            print(f"[REJECTED] {rejection_reason}. Rolling back.")
            promoted = False

        history.append(
            {
                "generation": gen,
                "candidate_train_pass_rate": candidate_score,
                "candidate_avg_latency_sec": candidate_latency,
                "char_count": candidate_chars,
                "promoted": promoted,
                "rejection_reason": rejection_reason,
                "changelog": upgrade.changelog,
            }
        )

    holdout_score = None
    holdout_latency = None
    holdout_scorecard = None
    if holdout_cases:
        print("\n[HOLDOUT VALIDATION] Testing best prompt on unseen holdout benchmark...")
        holdout_score, holdout_latency, _, holdout_scorecard = evaluate_prompt_on_cases(
            best_prompt, run_worker_fn, holdout_cases
        )
        print(f" -> Holdout Pass Rate: {holdout_score}% | Avg Latency: {holdout_latency}s")

    return {
        "best_prompt": best_prompt,
        "final_train_pass_rate": best_score,
        "baseline_avg_latency_sec": baseline_latency,
        "max_allowed_latency_sec": max_allowed_latency,
        "holdout_pass_rate": holdout_score,
        "holdout_avg_latency_sec": holdout_latency,
        "holdout_scorecard": holdout_scorecard,
        "history": history,
    }
