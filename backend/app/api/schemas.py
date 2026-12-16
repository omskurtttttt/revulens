"""Pydantic v2 request, response, and error schemas for the RevuLens API."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

PredictionLabel = Literal["Likely Genuine", "Potentially Computer-Generated"]
LanguageCode = Literal["en", "tl", "taglish", "unknown"]
SourcePlatform = Literal["shopee", "lazada", "tiktok", "other"]


def _validate_non_empty_text(value: str) -> str:
    """Reject empty or whitespace-only text inputs."""
    if not value.strip():
        raise ValueError("Review text must not be empty or whitespace only.")
    return value


class TextRequest(BaseModel):
    """Base request payload containing user-selected review text."""

    text: str = Field(..., description="Selected e-commerce review text.")

    @field_validator("text")
    @classmethod
    def check_text_not_blank(cls, value: str) -> str:
        return _validate_non_empty_text(value)


class ClassifyRequest(TextRequest):
    """Request payload for POST /classify."""


class ClassifyResponse(BaseModel):
    """Response payload for POST /classify."""

    label: PredictionLabel
    probability_cg: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    low_confidence: bool
    model_version: str
    truncated: bool
    language: LanguageCode


class ExplainRequest(TextRequest):
    """Request payload for POST /explain."""


class TokenContribution(BaseModel):
    """Word-level SHAP contribution entry."""

    word: str
    contribution: float


class ExplainResponse(BaseModel):
    """Response payload for POST /explain."""

    tokens: list[TokenContribution]
    base_value: float
    direction_note: str = "positive contribution pushes toward Computer-Generated"
    model_version: str


class ContributeRequest(TextRequest):
    """Request payload for POST /contribute."""

    consent: bool = Field(..., description="Explicit user consent to submit this review.")
    source_platform: SourcePlatform = "other"

    @field_validator("consent")
    @classmethod
    def require_explicit_consent(cls, value: bool) -> bool:
        if not value:
            raise ValueError("Explicit consent (consent=true) is required before contributing.")
        return value


class ContributeResponse(BaseModel):
    """Response payload for POST /contribute."""

    status: Literal["accepted", "rejected"]
    reason: str | None = None
    contribution_id: int | None = None


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    use_stub: bool


class ModelInfoResponse(BaseModel):
    """Response payload for GET /model-info."""

    model_version: str
    encoder_name: str
    training_date: str | None = None
    metrics_summary: dict[str, Any] = Field(default_factory=dict)


class ErrorDetail(BaseModel):
    """Structured error body."""

    code: str
    message: str


class ErrorResponse(BaseModel):
    """Unified error response envelope."""

    error: ErrorDetail
