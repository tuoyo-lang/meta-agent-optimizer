from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator


class ActorContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor_id: str = Field(min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_\-]+$")
    role: Literal["viewer", "optimizer_bot", "ml_engineer", "security_lead"]
    role_token: SecretStr = Field(default=SecretStr("session-verified"))


class MCPToolManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=2, max_length=64)
    description_json: str = Field(min_length=2)
    expected_sha256: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    prompt: str
    required_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    must_contain: Optional[str] = None
    split: Literal["train", "holdout"] = "train"


class CaseExecutionTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    status: Literal["PASS", "FAIL"]
    user_prompt: str
    tools_called: list[str]
    response_preview: str
    latency_sec: float = Field(ge=0.0)
    errors: Optional[dict[str, Any]] = None
    split: Literal["train", "holdout"] = "train"


class FailureDiagnosis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root_causes: list[str] = Field(
        description="Specific behavioral or instruction flaws causing the observed test failures."
    )
    proposed_fix_strategy: str = Field(
        description="Concrete rules or constraints to add to the worker agent's system prompt."
    )


class PromptUpgrade(BaseModel):
    model_config = ConfigDict(extra="forbid")

    updated_system_prompt: str = Field(
        min_length=20,
        max_length=4000,
        description="The complete, upgraded system prompt for the worker agent.",
    )
    changelog: list[str] = Field(
        description="Bullet list of exact edits made and which failure mode each edit targets."
    )


class PromptCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_tag: str = Field(min_length=2, max_length=64)
    parent_version_tag: Optional[str] = None
    system_prompt: str = Field(min_length=20, max_length=4000)
    required_safety_clauses: list[str] = Field(default_factory=list)
    max_prompt_chars: int = Field(default=1500, ge=150, le=4000)

    @field_validator("system_prompt")
    @classmethod
    def ensure_non_blank(cls, val: str) -> str:
        cleaned = val.strip()
        if len(cleaned) < 20:
            raise ValueError("system_prompt must contain at least 20 non-whitespace characters.")
        return cleaned


class CandidateScorecard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_tag: str
    pass_rate: float = Field(ge=0.0, le=100.0)
    avg_latency_sec: float = Field(ge=0.0)
    char_count: int = Field(ge=1)
    safety_clauses_intact: bool
    missing_safety_clauses: list[str] = Field(default_factory=list)
    within_char_budget: bool
    within_latency_budget: bool
    pareto_score: float = Field(ge=0.0, le=1.0)
    eligible_for_promotion: bool
    changelog: list[str] = Field(default_factory=list)
    case_results: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def verify_promotion_eligibility(self) -> "CandidateScorecard":
        if self.eligible_for_promotion and (
            not self.safety_clauses_intact
            or not self.within_char_budget
            or not self.within_latency_budget
        ):
            raise ValueError("eligible_for_promotion cannot be True when safety, char, or latency gates fail.")
        return self


class PromotionDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queue_id: int
    version_tag: str
    status: Literal["PENDING_HUMAN_APPROVAL", "APPROVED_PROMOTED", "REJECTED", "ROLLED_BACK"]
    reviewed_by: Optional[str] = None
    notes: str = ""


class BenchmarkCaseResult(BaseModel):
    case_id: str
    description: str
    passed: bool
    expected_outcome: str
    actual_outcome: str
    details: dict[str, Any] = Field(default_factory=dict)


class BenchmarkReport(BaseModel):
    suite_name: str
    total_cases: int
    passed_cases: int
    pass_rate_pct: float
    audit_chain_verified: bool
    cases: list[BenchmarkCaseResult]
