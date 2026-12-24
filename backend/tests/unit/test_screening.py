"""Unit tests for automated contribution screening."""

from pathlib import Path

from backend.app.data.schema import LABEL_GENUINE
from backend.app.db.session import create_db_engine, create_session_factory, init_db
from backend.app.retrain.pending_store import PendingStore
from backend.app.retrain.screening import screen_contribution, screen_pending_contributions


def test_screen_contribution_accepts_clean_supported_review() -> None:
    """Verify valid Filipino review from Shopee is eligible with provenance label 0."""
    decision = screen_contribution(
        "Maayos naman ang packaging at mabilis dumating yung order.",
        "shopee",
    )
    assert decision.status == "eligible"
    assert decision.reasons == []
    assert decision.provenance_label == LABEL_GENUINE
    assert decision.detected_language == "tl"


def test_screen_contribution_rejects_pii_duplicate_and_unsupported_provenance() -> None:
    """Verify screening flags PII, duplicates, and unsupported platforms."""
    pii = screen_contribution("Email me at buyer@example.com for details", "shopee")
    assert pii.status == "rejected"
    assert any(r.startswith("contains_pii:") for r in pii.reasons)

    dup = screen_contribution(
        "Maganda ang quality ng item!",
        "lazada",
        existing_normalized={"maganda ang quality ng item"},
    )
    assert dup.status == "rejected"
    assert "duplicate" in dup.reasons

    bad_src = screen_contribution("Maayos naman ang item na ito.", "other")
    assert bad_src.status == "rejected"
    assert "unsupported_provenance:other" in bad_src.reasons


def test_screen_pending_contributions_batch(tmp_path: Path) -> None:
    """Verify batch screening updates pending rows and catches within-batch duplicates."""
    db_path = tmp_path / "screen.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)

    with session_factory() as session:
        store = PendingStore(session)
        store.add(
            text="Sulit naman ang item at mabilis dumating.",
            source_platform="shopee",
            consent=True,
        )
        store.add(
            text="Sulit naman ang item at mabilis dumating!",
            source_platform="shopee",
            consent=True,
        )
        store.add(text="ok", source_platform="tiktok", consent=True)

        summary = screen_pending_contributions(store)
        assert summary == {"eligible": 1, "rejected": 2}
        assert store.count_by_status("eligible") == 1
        assert store.count_by_status("rejected") == 2
