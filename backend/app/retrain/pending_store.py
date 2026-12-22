"""Pending-data repository wrapping the contributions SQLAlchemy table."""

from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.data.dedup import normalize_for_dedup
from backend.app.db.models import ContributionRecord


class PendingStore:
    """Stores consented contributions awaiting screening and offline retraining.

    Contributions are never used for training directly from this store.
    """

    def __init__(self, session: Session) -> None:
        self.session = session

    def add(
        self,
        *,
        text: str,
        source_platform: str = "other",
        consent: bool,
        status: str = "pending",
        reject_reason: str | None = None,
        detected_language: str | None = None,
        provenance_label: int | None = None,
    ) -> ContributionRecord:
        """Persist a consented review contribution with no user-identifying metadata."""
        if not consent:
            raise ValueError("Cannot store contribution without explicit consent.")
        record = ContributionRecord(
            text=text.strip(),
            source_platform=source_platform,
            consent=True,
            status=status,
            reject_reason=reject_reason,
            detected_language=detected_language,
            provenance_label=provenance_label,
            screened_at=(datetime.now(UTC) if status != "pending" else None),
        )
        self.session.add(record)
        self.session.commit()
        self.session.refresh(record)
        return record

    def list_by_status(self, status: str) -> list[ContributionRecord]:
        """Return contribution records matching the given status ordered by id."""
        stmt = (
            select(ContributionRecord)
            .where(ContributionRecord.status == status)
            .order_by(ContributionRecord.id.asc())
        )
        return list(self.session.scalars(stmt).all())

    def count_by_status(self, status: str) -> int:
        """Return the number of contribution records with the given status."""
        stmt = (
            select(func.count())
            .select_from(ContributionRecord)
            .where(ContributionRecord.status == status)
        )
        return int(self.session.scalar(stmt) or 0)

    def existing_normalized_texts(self) -> set[str]:
        """Return normalized texts of all non-rejected contributions for dedup screening."""
        stmt = select(ContributionRecord.text).where(ContributionRecord.status != "rejected")
        rows = self.session.scalars(stmt).all()
        return {normalize_for_dedup(text) for text in rows}

    def mark_screened(
        self,
        record_id: int,
        *,
        status: str,
        reject_reason: str | None = None,
        detected_language: str | None = None,
        provenance_label: int | None = None,
    ) -> ContributionRecord:
        """Update screening status and metadata for an existing contribution."""
        record = self.session.get(ContributionRecord, record_id)
        if record is None:
            raise KeyError(f"Contribution record not found: {record_id}")
        record.status = status
        record.reject_reason = reject_reason
        if detected_language is not None:
            record.detected_language = detected_language
        if provenance_label is not None:
            record.provenance_label = provenance_label
        record.screened_at = datetime.now(UTC)
        self.session.commit()
        self.session.refresh(record)
        return record

    def mark_used(self, record_ids: list[int]) -> int:
        """Mark eligible contributions as consumed by a retraining cycle."""
        if not record_ids:
            return 0
        updated = 0
        for rec_id in record_ids:
            record = self.session.get(ContributionRecord, rec_id)
            if record is not None:
                record.status = "used"
                updated += 1
        self.session.commit()
        return updated
