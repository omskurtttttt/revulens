"""Integration tests for POST /explain using the deterministic stub model."""

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app


def test_explain_endpoint_returns_contract_payload() -> None:
    """Verify POST /explain returns tokens, base_value, direction_note, and model_version."""
    app = create_app(Settings(use_stub=True))
    with TestClient(app) as client:
        resp = client.post(
            "/explain",
            json={"text": "This product is exceptional and seamless."},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_version"] == "stub-v0001"
        assert body["direction_note"] == "positive contribution pushes toward Computer-Generated"
        assert isinstance(body["base_value"], float)
        assert len(body["tokens"]) > 0
        words = {t["word"] for t in body["tokens"]}
        assert "exceptional" in words


def test_explain_rejects_blank_text_and_handles_missing_model() -> None:
    """Verify 422 on blank input and 503 when explainer is not loaded."""
    stub_app = create_app(Settings(use_stub=True))
    with TestClient(stub_app) as client:
        r_422 = client.post("/explain", json={"text": "   "})
        assert r_422.status_code == 422
        assert r_422.json()["error"]["code"] == "VALIDATION_ERROR"

    no_model_app = create_app(Settings(use_stub=False))
    with TestClient(no_model_app) as client:
        r_503 = client.post("/explain", json={"text": "Okay naman ang item."})
        assert r_503.status_code == 503
        assert r_503.json()["error"]["code"] == "MODEL_NOT_LOADED"
