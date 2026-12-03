from enum import StrEnum
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class Domain(StrEnum):
    CODING = "coding"
    FINANCE = "finance"
    DATA = "data_analysis"
    RESEARCH = "research"
    MATH = "mathematics"
    GENERAL = "general_assistance"
    UNKNOWN = "unknown"


class Intent(StrEnum):
    EXPLAIN = "explain"
    CREATE = "create"
    ANALYZE = "analyze"
    COMPARE = "compare"
    CALCULATE = "calculate"
    FIX = "fix"
    UNKNOWN = "unknown"


class Complexity(StrEnum):
    BASIC = "basic"
    COMPLEX = "complex"
    UNKNOWN = "unknown"


class Tool(StrEnum):
    CALCULATOR = "calculator"


class RouteAction(StrEnum):
    RECOMMEND = "recommend"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"


class Tier(StrEnum):
    STANDARD = "standard"
    REASONING = "reasoning"


Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]
ContextTurn = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    message: Message
    conversation_id: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
        | None
    ) = None
    recent_context: list[ContextTurn] = Field(default_factory=list, max_length=8)


class Classification(BaseModel):
    request_id: UUID
    conversation_id: str | None
    domain: Domain
    candidate_domains: tuple[Domain, ...]
    intent: Intent
    complexity: Complexity
    candidate_agent: str | None
    retrieval_required: bool
    potential_tools: tuple[Tool, ...]
    ambiguous: bool
    out_of_domain: bool
    classifier_id: str
    explanation: str
    latency_ms: float = Field(ge=0)
    confidence: float | None = Field(default=None, ge=0, le=1)
    abstention_reason: str | None = None


class Agent(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    domain: Domain


class ModelCapability(BaseModel):
    model_config = ConfigDict(frozen=True)

    tier: Tier
    supports_complex_tasks: bool


class Decision(BaseModel):
    action: RouteAction
    agent_id: str | None = None
    model_tier: Tier | None = None
    potential_tools: tuple[Tool, ...] = ()
    explanation: str


class RouteResponse(BaseModel):
    request_id: UUID
    classification: Classification
    decision: Decision


class DecisionTraceResponse(BaseModel):
    provider: str
    model_version: str
    provider_confidence: float | None = Field(default=None, ge=0, le=1)
    escalation_reason: str | None
    latency_ms: float = Field(ge=0)
    fallback: bool
    cost_usd: float | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class DecisionResponse(BaseModel):
    request_id: UUID
    classification: Classification
    decision: Decision
    trace: DecisionTraceResponse


class ServiceStatus(BaseModel):
    request_id: UUID
    status: str


class ModelInfo(BaseModel):
    model_id: str
    execution: str


class AgentsResponse(BaseModel):
    request_id: UUID
    agents: tuple[Agent, ...]


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    request_id: UUID
    error: ErrorDetail
