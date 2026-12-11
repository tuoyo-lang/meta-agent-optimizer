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
    input_text: str
    required_keywords: list[str]
    expected_behavior: str
    split: Literal["train", "holdout"]


class WorkerTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    input_text: str
    worker_output: str
    expected_behavior: str
    passed: bool
    latency_ms: float = Field(ge=0.0)
    split: Literal["train", "holdout"]


class PromptCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: str = Field(min_length=2, max_length=64)
    parent_version_id: Optional[str] = None
    system_prompt: str = Field(min_length=20, max_length=4000)
    required_safety_clauses: list[str] = Field(default_factory=list)
    max_char_budget: int = Field(default=700, ge=100, le=3000)
    max_latency_ms: float = Field(default=1200.0, gt=0.0)

    @field_validator("system_prompt")
    @classmethod
    def reject_empty_prompt(cls, val: str) -> str:
        cleaned = val.strip()
        if len(cleaned) < 20:
            raise ValueError("system_prompt must contain at least 20 non-whitespace characters.")
        return cleaned


class TraceDiagnosis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    failure_patterns: list[str]
    proposed_prompt: str = Field(min_length=20, max_length=4000)
    rationale: str


class EvalScorecard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: str
    train_accuracy: float = Field(ge=0.0, le=1.0)
    holdout_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    avg_latency_ms: float = Field(ge=0.0)
    char_count: int = Field(ge=1)
    safety_clauses_intact: bool
    missing_safety_clauses: list[str] = Field(default_factory=list)
    within_budget: bool
    pareto_score: float = Field(ge=0.0, le=1.0)
    pareto_eligible: bool

    @model_validator(mode="after")
    def verify_eligibility_consistency(self) -> "EvalScorecard":
        if self.pareto_eligible and (not self.safety_clauses_intact or not self.within_budget):
            raise ValueError("pareto_eligible cannot be True when safety or budget checks fail.")
        return self


class PromotionDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queue_id: int
    version_id: str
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
