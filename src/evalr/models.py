from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Case(Record):
    id: str
    input: str
    context: str
    expected_answer: str
    tags: list[str] = Field(default_factory=list)
    expect_refusal: bool = False
    json_schema: dict[str, Any] | None = None


class Trace(Record):
    trace_id: str
    prompt: str
    response: str
    latency: float = Field(ge=0, description="Milliseconds")
    tokens: "Tokens"
    context: str = ""
    expected_answer: str | None = None
    tags: list[str] = Field(default_factory=list)
    expect_refusal: bool = False
    json_schema: dict[str, Any] | None = None


class Tokens(Record):
    input: int = Field(default=0, ge=0)
    output: int = Field(default=0, ge=0)
    known: bool = True


class Completion(Record):
    content: str
    provider: str
    model: str
    latency_ms: float = Field(ge=0)
    tokens: Tokens
    cost_usd: float | None = Field(default=None, ge=0)
    attempts: int = 1


class Verdict(Record):
    grounded: bool
    reason: str
    judge_model: str = ""


class CalibrationCase(Record):
    id: str
    context: str
    question: str
    answer: str
    grounded: bool


class CalibrationResult(Record):
    id: str
    expected: bool
    verdict: Verdict


class Result(Record):
    id: str
    input: str
    expected: str
    response: str
    tags: list[str]
    completion: Completion | None = None
    exact: bool = False
    semantic: float = 0.0
    judge: Verdict | None = None
    guardrails: dict[str, bool] = Field(default_factory=dict)
    error: str | None = None
    previous_response: str | None = None
    previous_latency_ms: float | None = None
    previous_tokens: Tokens | None = None
    diff: str = ""
    regression: bool = False

    @property
    def passed(self) -> bool:
        return (
            self.error is None
            and self.judge is not None
            and self.judge.grounded
            and all(self.guardrails.values())
            and (self.exact or self.semantic >= 0.85)
        )


class Metrics(Record):
    cases: int
    exact_rate: float
    semantic_mean: float
    groundedness: float
    guardrail_pass_rate: float
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    input_tokens: int
    output_tokens: int
    token_known_turns: int
    cost_per_turn_usd: float | None
    known_cost_turns: int
    regressions: int
    errors: int
    judge_agreement: float | None
    judge_false_positive_rate: float | None


class Run(Record):
    id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    mode: Literal["golden", "replay"]
    suite: str
    prompt: str
    candidate: str
    judge: str
    embedding: str
    baseline_id: str | None = None
    baseline_groundedness: float | None = None
    results: list[Result]
    calibration: list[CalibrationResult] = Field(default_factory=list)
    metrics: Metrics
