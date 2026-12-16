"""Unit tests for API schemas and unified error response handling."""

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.api.schemas import (
    ClassifyRequest,
    ClassifyResponse,
    ContributeRequest,
    ExplainResponse,
    TokenContribution,
)
from backend.app.main import AppError, create_app


def test_classify_request_rejects_blank_text() -> None:
    """Verify empty or whitespace-only text fails validation."""
    with pytest.raises(ValidationError):
        ClassifyRequest(text="   \n\t ")


def test_classify_response_restricts_labels() -> None:
    """Verify only thesis-approved labels are accepted."""
    valid = ClassifyResponse(
        label="Likely Genuine",
        probability_cg=0.2,
        confidence=0.8,
        low_confidence=False,
        model_version="v0001",
        truncated=False,
        language="tl",
    )
    assert valid.label == "Likely Genuine"

    with pytest.raises(ValidationError):
        ClassifyResponse(
            label="Fake Review",  # type: ignore[arg-type]
            probability_cg=0.9,
            confidence=0.9,
            low_confidence=False,
            model_version="v0001",
            truncated=False,
            language="en",
        )


def test_contribute_request_requires_true_consent() -> None:
    """Verify contributions without explicit consent=true are rejected."""
    with pytest.raises(ValidationError):
        ContributeRequest(text="Maganda ang quality.", consent=False, source_platform="shopee")

    ok = ContributeRequest(text="Maganda ang quality.", consent=True, source_platform="shopee")
    assert ok.consent is True


def test_explain_response_defaults() -> None:
    """Verify ExplainResponse carries the required direction note."""
    resp = ExplainResponse(
        tokens=[TokenContribution(word="maganda", contribution=-0.12)],
        base_value=0.5,
        model_version="v0001",
    )
    assert resp.direction_note == "positive contribution pushes toward Computer-Generated"


def test_unified_error_shape_for_validation_and_app_errors() -> None:
    """Verify 422 validation errors and AppError return { 'error': { 'code', 'message' } }."""
    app = create_app()
    router = APIRouter()

    @router.post("/test-validate")
    def validate_endpoint(payload: ClassifyRequest) -> dict[str, str]:
        return {"ok": payload.text}

    @router.get("/test-app-error")
    def app_error_endpoint() -> dict[str, str]:
        raise AppError(code="MODEL_NOT_READY", message="Model is not loaded.", status_code=503)

    app.include_router(router)
    client = TestClient(app)

    r_val = client.post("/test-validate", json={"text": "   "})
    assert r_val.status_code == 422
    body_val = r_val.json()
    assert set(body_val.keys()) == {"error"}
    assert body_val["error"]["code"] == "VALIDATION_ERROR"
    assert "empty" in body_val["error"]["message"].lower()

    r_app = client.get("/test-app-error")
    assert r_app.status_code == 503
    assert r_app.json() == {
        "error": {"code": "MODEL_NOT_READY", "message": "Model is not loaded."}
    }

    r_404 = client.get("/does-not-exist")
    assert r_404.status_code == 404
    assert r_404.json()["error"]["code"] == "HTTP_404"
