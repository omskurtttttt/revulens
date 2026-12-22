"""Unit tests for SQLAlchemy models, session initialization, and PendingStore."""

from pathlib import Path

import pytest

from backend.app.db.models import ContributionRecord, ModelVersionRecord, RetrainRunRecord
from backend.app.db.session import create_db_engine, create_session_factory, init_db
from backend.app.retrain.pending_store import PendingStore


def test_contribution_table_has_no_user_identifying_columns() -> None:
    """Verify privacy invariant: contributions table has no IP, username, profile, or image."""
    column_names = {col.name for col in ContributionRecord.__table__.columns}
    forbidden = {"ip", "ip_address", "username", "user_id", "profile", "avatar", "image"}
    assert column_names.isdisjoint(forbidden)
    assert {"id", "text", "source_platform", "consent", "status", "reject_reason"} <= column_names


def test_pending_store_crud_lifecycle(tmp_path: Path) -> None:
    """Verify SQLite init, insert, list, count, dedup lookup, screening update, and mark_used."""
    db_path = tmp_path / "data" / "revulens_test.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)

    with session_factory() as session:
        store = PendingStore(session)
        with pytest.raises(ValueError, match="consent"):
            store.add(text="No consent", source_platform="shopee", consent=False)

        rec = store.add(
            text="Maganda naman yung packaging at mabilis dumating.",
            source_platform="shopee",
            consent=True,
        )
        assert rec.id is not None
        assert rec.status == "pending"
        assert store.count_by_status("pending") == 1
        assert "maganda naman yung packaging at mabilis dumating" in (
            store.existing_normalized_texts()
        )

        updated = store.mark_screened(
            rec.id,
            status="eligible",
            detected_language="tl",
            provenance_label=0,
        )
        assert updated.status == "eligible"
        assert updated.screened_at is not None
        assert store.count_by_status("eligible") == 1
        assert len(store.list_by_status("eligible")) == 1

        used_count = store.mark_used([rec.id])
        assert used_count == 1
        assert store.count_by_status("used") == 1

        # Smoke-check other ORM tables exist in the same schema.
        assert session.query(ModelVersionRecord).count() == 0
        assert session.query(RetrainRunRecord).count() == 0
