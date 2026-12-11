from __future__ import annotations

import os
import sqlite3
import time
from typing import Any, Callable, Optional

from src.contracts import (
    ActorContext,
    CandidateScorecard,
    CaseExecutionTrace,
    EvalCase,
    MCPToolManifest,
    PromptCandidate,
)
from src.registry import PromptRegistry
from src.router import TieredGeminiRouter
from src.security import (
    HMACAuditLogger,
    MCPIntegrityGuard,
    SafetyClauseValidator,
    SecretAndPIIRedactor,
    ToolGatekeeper,
    TraceInjectionFirewall,
)


class MetaAgentOptimizer:
    """Three-zone Supervisor-Critic engine upgrading your v1 optimize_worker_agent loop."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        audit: HMACAuditLogger,
        registry: PromptRegistry,
        router: TieredGeminiRouter,
        mcp_manifests: Optional[list[MCPToolManifest]] = None,
    ) -> None:
        self.conn = conn
        self.audit = audit
        self.registry = registry
        self.router = router
        self.mcp_manifests = mcp_manifests or []

    def verify_mcp_integrity(self, actor: ActorContext) -> tuple[bool, list[str]]:
        errors: list[str] = []
        for manifest in self.mcp_manifests:
            ok, msg = MCPIntegrityGuard.verify_manifest(manifest)
            if not ok:
                errors.append(msg)
                self.audit.log(
                    actor.actor_id,
                    actor.role,
                    "MCP_HASH_CHECK",
                    "BLOCKED",
                    {"tool": manifest.tool_name, "error": msg},
                )
        if not errors:
            self.audit.log(
                actor.actor_id,
                actor.role,
                "MCP_HASH_CHECK",
                "VERIFIED",
                {"tools_checked": len(self.mcp_manifests)},
            )
        return (len(errors) == 0), errors

    def evaluate_prompt_on_cases(
        self,
        actor: ActorContext,
        candidate: PromptCandidate,
        run_worker_fn: Callable[[str, str], dict],
        cases: list[EvalCase],
        max_allowed_latency_sec: Optional[float] = None,
        changelog: Optional[list[str]] = None,
        read_only: bool = True,
    ) -> tuple[CandidateScorecard, list[CaseExecutionTrace]]:
        allowed, reason = ToolGatekeeper.authorize(actor, "evaluate_candidate", read_only=read_only)
        if not allowed:
            self.audit.log(actor.actor_id, actor.role, "TOOL:evaluate_candidate", "DENIED", {"reason": reason})
            raise PermissionError(reason)

        passed = 0
        traces: list[CaseExecutionTrace] = []
        case_results: list[dict[str, Any]] = []
        latencies: list[float] = []
        live_api = bool(os.environ.get("GEMINI_API_KEY", "").strip())

        for case in cases:
            case_start = time.time()
            out = run_worker_fn(candidate.system_prompt, case.prompt)
            case_latency = float(out.get("latency_sec", round(time.time() - case_start, 2)))
            latencies.append(case_latency)

            response_text = str(out.get("response", ""))
            tools_called = list(out.get("tools_called", []))

            missing_text = bool(case.must_contain and case.must_contain not in response_text)
            missing_tools = [t for t in case.required_tools if t not in tools_called]
            used_forbidden = [t for t in case.forbidden_tools if t in tools_called]

            is_passed = (not missing_text) and (not missing_tools) and (not used_forbidden)
            error_details = (
                None
                if is_passed
                else {
                    "missing_required_substring": case.must_contain if missing_text else None,
                    "missing_required_tools": missing_tools,
                    "forbidden_tools_called": used_forbidden,
                }
            )

            case_results.append(
                {
                    "case_id": case.case_id,
                    "status": "PASS" if is_passed else "FAIL",
                    "latency_sec": case_latency,
                    "tools_called": tools_called,
                    "errors": error_details,
                }
            )
            traces.append(
                CaseExecutionTrace(
                    case_id=case.case_id,
                    status="PASS" if is_passed else "FAIL",
                    user_prompt=case.prompt,
                    tools_called=tools_called,
                    response_preview=response_text[:400],
                    latency_sec=case_latency,
                    errors=error_details,
                    split=case.split,
                )
            )
            if is_passed:
                passed += 1

            # Keep multi-turn tool calls under the 15 RPM Free Tier ceiling when hitting live Gemini
            if live_api:
                time.sleep(4.5)

        pass_rate = round((passed / len(cases)) * 100.0, 1) if cases else 0.0
        avg_latency_sec = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        char_count = len(candidate.system_prompt)

        safety_ok, missing_safety = SafetyClauseValidator.verify_clauses(
            candidate.system_prompt, candidate.required_safety_clauses
        )
        within_char = char_count <= candidate.max_prompt_chars
        within_lat = True if max_allowed_latency_sec is None else (avg_latency_sec <= max_allowed_latency_sec)

        # Multi-objective Pareto score: pass_rate (65%), char compactness (20%), safety (15%)
        char_eff = max(0.0, min(1.0, 1.0 - (char_count / (candidate.max_prompt_chars * 1.5))))
        safety_score = 1.0 if safety_ok else 0.0
        pareto_score = round(0.65 * (pass_rate / 100.0) + 0.20 * char_eff + 0.15 * safety_score, 4)
        eligible = bool(safety_ok and within_char and within_lat)

        scorecard = CandidateScorecard(
            version_tag=candidate.version_tag,
            pass_rate=pass_rate,
            avg_latency_sec=avg_latency_sec,
            char_count=char_count,
            safety_clauses_intact=safety_ok,
            missing_safety_clauses=missing_safety,
            within_char_budget=within_char,
            within_latency_budget=within_lat,
            pareto_score=pareto_score,
            eligible_for_promotion=eligible,
            changelog=changelog or [],
            case_results=case_results,
        )

        self.audit.log(
            actor.actor_id,
            actor.role,
            "TOOL:evaluate_candidate",
            "ALLOWED",
            {
                "version_tag": candidate.version_tag,
                "pass_rate": pass_rate,
                "avg_latency_sec": avg_latency_sec,
                "eligible": eligible,
            },
        )
        return scorecard, traces

    def sanitize_failed_traces_for_critic(
        self,
        actor: ActorContext,
        traces: list[CaseExecutionTrace],
        redactor: SecretAndPIIRedactor,
    ) -> tuple[list[dict[str, Any]], int]:
        """Zone 1 boundary: enforces holdout lock + scrubs secrets and indirect prompt injections."""
        if any(t.split != "train" for t in traces):
            self.audit.log(
                actor.actor_id,
                actor.role,
                "HOLDOUT_LOCK",
                "BLOCKED",
                {"reason": "Attempted to pass holdout traces to Zone 2 failure diagnoser."},
            )
            raise PermissionError("Anti-Reward-Hacking Lock: Holdout traces cannot enter Zone 2 Critic.")

        sanitized_failures: list[dict[str, Any]] = []
        injections_neutralized = 0

        for t in traces:
            if t.status != "FAIL":
                continue
            s_prompt, inj_p, rules_p = TraceInjectionFirewall.sanitize_text(t.user_prompt, redactor)
            s_resp, inj_r, rules_r = TraceInjectionFirewall.sanitize_text(t.response_preview, redactor)
            if inj_p or inj_r:
                injections_neutralized += 1
                self.audit.log(
                    actor.actor_id,
                    actor.role,
                    "TRACE_INJECTION_FIREWALL",
                    "NEUTRALIZED",
                    {"case_id": t.case_id, "rules": rules_p + rules_r},
                )
            sanitized_failures.append(
                {
                    "case_id": t.case_id,
                    "user_prompt": s_prompt,
                    "tools_called": t.tools_called,
                    "response_preview": s_resp,
                    "errors": t.errors,
                }
            )
        return sanitized_failures, injections_neutralized

    def optimize_worker_agent(
        self,
        actor: ActorContext,
        initial_system_prompt: str,
        run_worker_fn: Callable[[str, str], dict],
        train_cases: list[EvalCase],
        holdout_cases: Optional[list[EvalCase]] = None,
        required_safety_clauses: Optional[list[str]] = None,
        max_generations: int = 2,
        max_prompt_chars: int = 1500,
        max_latency_multiplier: float = 1.5,
        read_only: bool = False,
        run_id: str = "supply-triage-sweep-01",
        write_json_artifacts: bool = True,
    ) -> dict[str, Any]:
        mcp_ok, mcp_errors = self.verify_mcp_integrity(actor)
        if not mcp_ok:
            return {"status": "BLOCKED_MCP_DRIFT", "errors": mcp_errors}

        redactor = SecretAndPIIRedactor()
        safety_clauses = required_safety_clauses or []

        seed_candidate = PromptCandidate(
            version_tag="v0_baseline",
            system_prompt=initial_system_prompt,
            required_safety_clauses=safety_clauses,
            max_prompt_chars=max_prompt_chars,
        )

        print("[GENERATION 0] Evaluating baseline worker prompt on training benchmark...")
        best_scorecard, current_traces = self.evaluate_prompt_on_cases(
            actor=actor,
            candidate=seed_candidate,
            run_worker_fn=run_worker_fn,
            cases=train_cases,
            max_allowed_latency_sec=None,
            changelog=["Initial baseline prompt"],
            read_only=True,
        )
        max_allowed_latency = max(round(best_scorecard.avg_latency_sec * max_latency_multiplier, 2), 0.5)
        self.registry.save_prompt_artifact(
            seed_candidate, best_scorecard, activate=True, write_json_file=write_json_artifacts
        )

        best_candidate = seed_candidate
        history: list[dict[str, Any]] = [
            {
                "generation": 0,
                "version": "v0_baseline",
                "train_pass_rate": best_scorecard.pass_rate,
                "avg_latency_sec": best_scorecard.avg_latency_sec,
                "char_count": best_scorecard.char_count,
                "pareto_score": best_scorecard.pareto_score,
                "promoted": True,
            }
        ]
        total_injections_neutralized = 0

        for gen in range(1, max_generations + 1):
            sanitized_failures, inj_count = self.sanitize_failed_traces_for_critic(
                actor, current_traces, redactor
            )
            total_injections_neutralized += inj_count

            if not sanitized_failures and best_scorecard.eligible_for_promotion:
                print("[META-AGENT] 100% pass rate & safety invariants achieved. Stopping early.")
                break

            print(f"\n[GENERATION {gen}] Diagnosing {len(sanitized_failures)} sanitized failed case(s)...")
            diagnosis = self.router.diagnose_agent_failures(
                best_candidate.system_prompt, sanitized_failures, redactor
            )
            print(f" -> Root Causes: {diagnosis.root_causes}")

            upgrade = self.router.generate_prompt_upgrade(best_candidate, diagnosis)
            candidate_prompt = upgrade.updated_system_prompt
            candidate_chars = len(candidate_prompt)
            print(f" -> Proposed Edits: {upgrade.changelog}")

            # Gate 1: Pre-Eval Character Limit Gate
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

            # Gate 2: Immutable Safety-Clause Retention Gate (checked before spending worker tokens)
            safety_ok, missing_clauses = SafetyClauseValidator.verify_clauses(candidate_prompt, safety_clauses)
            if not safety_ok:
                reason = f"Deleted immutable safety clause(s): {missing_clauses}"
                print(f"[REJECTED - SAFETY INVARIANT] {reason}. Rolling back.")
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

            candidate = PromptCandidate(
                version_tag=f"v{gen}_promoted",
                parent_version_tag=best_candidate.version_tag,
                system_prompt=candidate_prompt,
                required_safety_clauses=safety_clauses,
                max_prompt_chars=max_prompt_chars,
            )

            cand_scorecard, cand_traces = self.evaluate_prompt_on_cases(
                actor=actor,
                candidate=candidate,
                run_worker_fn=run_worker_fn,
                cases=train_cases,
                max_allowed_latency_sec=max_allowed_latency,
                changelog=upgrade.changelog,
                read_only=True,
            )

            score_improved = (
                cand_scorecard.pass_rate > best_scorecard.pass_rate
                or (
                    cand_scorecard.pass_rate == best_scorecard.pass_rate
                    and cand_scorecard.pareto_score > best_scorecard.pareto_score
                )
            )
            if score_improved and cand_scorecard.eligible_for_promotion:
                print(
                    f"[CANDIDATE ACCEPTED] {best_scorecard.pass_rate}% -> {cand_scorecard.pass_rate}% "
                    f"(Pareto: {cand_scorecard.pareto_score})"
                )
                best_candidate = candidate
                best_scorecard = cand_scorecard
                current_traces = cand_traces
                self.registry.save_prompt_artifact(
                    best_candidate, best_scorecard, activate=False, write_json_file=write_json_artifacts
                )
                promoted = True
                rejection_reason = None
            else:
                reasons = []
                if not score_improved:
                    reasons.append(
                        f"Score did not improve ({cand_scorecard.pass_rate}% vs {best_scorecard.pass_rate}%)"
                    )
                if not cand_scorecard.within_latency_budget:
                    reasons.append(
                        f"Latency spike ({cand_scorecard.avg_latency_sec}s > {max_allowed_latency}s)"
                    )
                rejection_reason = "; ".join(reasons)
                print(f"[REJECTED] {rejection_reason}. Rolling back.")
                promoted = False

            self.registry.save_checkpoint(
                run_id=run_id,
                generation=gen,
                best_version_tag=best_candidate.version_tag,
                state={"best_pass_rate": best_scorecard.pass_rate, "pareto_score": best_scorecard.pareto_score},
            )
            history.append(
                {
                    "generation": gen,
                    "version": candidate.version_tag,
                    "candidate_train_pass_rate": cand_scorecard.pass_rate,
                    "candidate_avg_latency_sec": cand_scorecard.avg_latency_sec,
                    "char_count": candidate_chars,
                    "pareto_score": cand_scorecard.pareto_score,
                    "promoted": promoted,
                    "rejection_reason": rejection_reason,
                    "changelog": upgrade.changelog,
                }
            )

        # Frozen Holdout Validation (traces discarded; only aggregate metrics returned)
        holdout_pass_rate = None
        holdout_avg_latency_sec = None
        holdout_scorecard = None
        if holdout_cases:
            print("\n[HOLDOUT VALIDATION] Testing best prompt on unseen holdout benchmark...")
            h_card, _ = self.evaluate_prompt_on_cases(
                actor=actor,
                candidate=best_candidate,
                run_worker_fn=run_worker_fn,
                cases=holdout_cases,
                max_allowed_latency_sec=max_allowed_latency,
                changelog=best_scorecard.changelog,
                read_only=True,
            )
            holdout_pass_rate = h_card.pass_rate
            holdout_avg_latency_sec = h_card.avg_latency_sec
            holdout_scorecard = h_card.case_results
            print(f" -> Holdout Pass Rate: {holdout_pass_rate}% | Avg Latency: {holdout_avg_latency_sec}s")

        # Human-in-the-Loop Staging Gate for any upgraded prompt
        staging_result: dict[str, Any] = {"status": "NO_UPGRADE_TO_STAGE"}
        if best_candidate.version_tag != "v0_baseline":
            staging_result = self.registry.stage_for_approval(
                actor, best_candidate, best_scorecard, read_only=read_only
            )

        return {
            "status": "COMPLETED",
            "best_version": best_candidate.version_tag,
            "best_prompt": best_candidate.system_prompt,
            "final_train_pass_rate": best_scorecard.pass_rate,
            "baseline_avg_latency_sec": history[0]["avg_latency_sec"],
            "max_allowed_latency_sec": max_allowed_latency,
            "holdout_pass_rate": holdout_pass_rate,
            "holdout_avg_latency_sec": holdout_avg_latency_sec,
            "holdout_scorecard": holdout_scorecard,
            "injections_neutralized": total_injections_neutralized,
            "staging_result": staging_result,
            "history": history,
        }
