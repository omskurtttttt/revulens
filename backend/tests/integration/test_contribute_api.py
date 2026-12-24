"""Integration tests for consent-gated POST /contribute and automated screening."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.retrain.pending_store import PendingStore


def _make_app(tmp_path: Path) -> object:
    db_path = tmp_path / "contrib_test.db"
    return create_app(Settings(use_stub=True, database_url=f"sqlite:///{db_path.as_posix()}"))


def test_contribute_rejects_without_consent(tmp_path: Path) -> None:
    """Verify consent=false is rejected with 422 unified error envelope."""
    app = _make_app(tmp_path)
    with TestClient(app) as client:  # type: ignore[arg-type]
        resp = client.post(
            "/contribute",
            json={
                "text": "Maayos naman ang item at mabilis dumating.",
                "consent": False,
                "source_platform": "shopee",
            },
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "VALIDATION_ERROR"


def test_contribute_accepts_clean_and_rejects_duplicate_and_redacts_pii(tmp_path: Path) -> None:
    """Verify accepted, duplicate-rejected, and PII-redacted paths in PendingStore."""
    app = create_app(
        Settings(use_stub=True, database_url=f"sqlite:///{(tmp_path / 'c.db').as_posix()}")
    )
    with TestClient(app) as client:
        r_ok = client.post(
            "/contribute",
            json={
                "text": "Maayos naman ang item at mabilis dumating.",
                "consent": True,
                "source_platform": "shopee",
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "accepted"
        assert r_ok.json()["contribution_id"] is not None

        r_dup = client.post(
            "/contribute",
            json={
                "text": "maayos naman ang item at mabilis dumating!",
                "consent": True,
                "source_platform": "lazada",
            },
        )
        assert r_dup.status_code == 200
        assert r_dup.json()["status"] == "rejected"
        assert "duplicate" in r_dup.json()["reason"]

        r_pii = client.post(
            "/contribute",
            json={
                "text": "Contact me at test@example.com for details.",
                "consent": True,
                "source_platform": "tiktok",
            },
        )
        assert r_pii.status_code == 200
        assert r_pii.json()["status"] == "rejected"
        assert "contains_pii" in r_pii.json()["reason"]

        with app.state.session_factory() as session:
            store = PendingStore(session)
            assert store.count_by_status("eligible") == 1
            rejected = store.list_by_status("rejected")
            assert len(rejected) == 2
            assert any("[EMAIL]" in r.text for r in rejected)
            assert all("test@example.com" not in r.text for r in rejected)
