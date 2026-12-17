"""Integration tests for /health, /model-info, and /classify using the stub model."""

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app


def test_health_and_model_info_with_stub() -> None:
    """Verify /health and /model-info report loaded stub metadata."""
    app = create_app(Settings(use_stub=True))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model_loaded": True, "use_stub": True}

        info = client.get("/model-info")
        assert info.status_code == 200
        body = info.json()
        assert body["model_version"] == "stub-v0001"
        assert body["encoder_name"] == "stub-hash-encoder"
        assert body["metrics_summary"] == {"stub": True}


def test_classify_end_to_end_on_stub() -> None:
    """Verify /classify returns the thesis API contract on valid input."""
    app = create_app(Settings(use_stub=True, max_words=10))
    with TestClient(app) as client:
        resp = client.post(
            "/classify",
            json={"text": "Maayos naman ang item at mabilis ang delivery po, salamat."},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["label"] in {"Likely Genuine", "Potentially Computer-Generated"}
        assert 0.0 <= body["probability_cg"] <= 1.0
        assert 0.0 <= body["confidence"] <= 1.0
        assert isinstance(body["low_confidence"], bool)
        assert body["model_version"] == "stub-v0001"
        assert body["truncated"] is False
        assert body["language"] == "tl"


def test_classify_truncates_over_max_words() -> None:
    """Verify /classify sets truncated=true when text exceeds max_words."""
    app = create_app(Settings(use_stub=True, max_words=4))
    with TestClient(app) as client:
        resp = client.post(
            "/classify",
            json={"text": "one two three four five six"},
        )
        assert resp.status_code == 200
        assert resp.json()["truncated"] is True


def test_classify_rejects_blank_text_with_unified_error() -> None:
    """Verify empty/whitespace text returns 422 with unified error shape."""
    app = create_app(Settings(use_stub=True))
    with TestClient(app) as client:
        resp = client.post("/classify", json={"text": "   \t  "})
        assert resp.status_code == 422
        body = resp.json()
        assert set(body.keys()) == {"error"}
        assert body["error"]["code"] == "VALIDATION_ERROR"


def test_degraded_health_and_503_when_model_not_loaded() -> None:
    """Verify /health reports degraded and /classify returns 503 if no model is loaded."""
    app = create_app(Settings(use_stub=False))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "degraded", "model_loaded": False, "use_stub": False}

        resp = client.post("/classify", json={"text": "Okay naman ang product."})
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "MODEL_NOT_LOADED"
