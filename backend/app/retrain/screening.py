"""Automated screening for contributed reviews entering the pending-data pool.

Labels follow provenance: after deployment, accepted contributions receive
LABEL_GENUINE (0, presumed authentic). There is no CG pairing or generation post-deployment.
"""

from dataclasses import dataclass, field

from backend.app.data.dedup import normalize_for_dedup
from backend.app.data.quality_checks import check_review_quality
from backend.app.data.schema import LABEL_GENUINE
from backend.app.retrain.pending_store import PendingStore

SUPPORTED_PROVENANCE_PLATFORMS = frozenset({"shopee", "lazada", "tiktok"})
DEFAULT_ALLOWED_LANGUAGES = frozenset({"en", "tl", "taglish"})


@dataclass(frozen=True)
class ScreeningDecision:
    """Outcome of automated screening for a single contribution."""

    status: str  # "eligible" or "rejected"
    reasons: list[str] = field(default_factory=list)
    detected_language: str = "unknown"
    provenance_label: int | None = None

    @property
    def reject_reason_text(self) -> str | None:
        """Join rejection reasons as a compact semicolon-delimited string."""
        return "; ".join(self.reasons) if self.reasons else None


def screen_contribution(
    text: str,
    source_platform: str,
    *,
    existing_normalized: set[str] | None = None,
    min_words: int = 3,
    allowed_languages: frozenset[str] = DEFAULT_ALLOWED_LANGUAGES,
    require_supported_platform: bool = True,
) -> ScreeningDecision:
    """Check quality, language, PII, duplicates, and provenance for one contribution."""
    quality = check_review_quality(
        text,
        min_words=min_words,
        allowed_languages=set(allowed_languages),
        existing_normalized=existing_normalized,
        reject_pii=True,
    )
    reasons = list(quality.reasons)

    platform_key = source_platform.strip().lower()
    if require_supported_platform and platform_key not in SUPPORTED_PROVENANCE_PLATFORMS:
        reasons.append(f"unsupported_provenance:{platform_key or 'unknown'}")

    if reasons:
        return ScreeningDecision(
            status="rejected",
            reasons=reasons,
            detected_language=quality.detected_language,
            provenance_label=None,
        )

    return ScreeningDecision(
        status="eligible",
        reasons=[],
        detected_language=quality.detected_language,
        provenance_label=LABEL_GENUINE,
    )


def screen_pending_contributions(
    store: PendingStore,
    *,
    min_words: int = 3,
    allowed_languages: frozenset[str] = DEFAULT_ALLOWED_LANGUAGES,
    require_supported_platform: bool = True,
) -> dict[str, int]:
    """Screen all 'pending' rows in PendingStore and return counts of eligible/rejected."""
    pending = store.list_by_status("pending")
    seen_normalized = {
        normalize_for_dedup(rec.text) for rec in store.list_by_status("eligible")
    } | {normalize_for_dedup(rec.text) for rec in store.list_by_status("used")}

    counts = {"eligible": 0, "rejected": 0}
    for rec in pending:
        decision = screen_contribution(
            rec.text,
            rec.source_platform,
            existing_normalized=seen_normalized,
            min_words=min_words,
            allowed_languages=allowed_languages,
            require_supported_platform=require_supported_platform,
        )
        store.mark_screened(
            rec.id,
            status=decision.status,
            reject_reason=decision.reject_reason_text,
            detected_language=decision.detected_language,
            provenance_label=decision.provenance_label,
        )
        if decision.status == "eligible":
            seen_normalized.add(normalize_for_dedup(rec.text))
            counts["eligible"] += 1
        else:
            counts["rejected"] += 1
    return counts
