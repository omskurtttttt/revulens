"""Contribution endpoint for POST /contribute (consent-gated pending-data store)."""

from fastapi import APIRouter, Request, status

from backend.app.api.schemas import ContributeRequest, ContributeResponse
from backend.app.data.quality_checks import redact_pii
from backend.app.retrain.pending_store import PendingStore
from backend.app.retrain.screening import screen_contribution

router = APIRouter(tags=["contribute"])


@router.post("/contribute", response_model=ContributeResponse)
def contribute_review(request: Request, payload: ContributeRequest) -> ContributeResponse:
    """Screen and store a consented review in the pending-data repository only.

    Never trains directly on submitted reviews and stores no user-identifying metadata.
    """
    from backend.app.main import AppError

    if not payload.consent:
        raise AppError(
            code="CONSENT_REQUIRED",
            message="Explicit consent (consent=true) is required before contributing.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        raise AppError(
            code="DATABASE_NOT_READY",
            message="Contribution repository is not initialized.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    with session_factory() as session:
        store = PendingStore(session)
        existing = store.existing_normalized_texts()
        decision = screen_contribution(
            payload.text,
            payload.source_platform,
            existing_normalized=existing,
        )

        # Redact detected PII spans before persisting rejected entries.
        text_to_store = (
            redact_pii(payload.text)
            if any(r.startswith("contains_pii:") for r in decision.reasons)
            else payload.text
        )

        record = store.add(
            text=text_to_store,
            source_platform=payload.source_platform,
            consent=True,
            status=decision.status,
            reject_reason=decision.reject_reason_text,
            detected_language=decision.detected_language,
            provenance_label=decision.provenance_label,
        )

    return ContributeResponse(
        status="accepted" if decision.status == "eligible" else "rejected",
        reason=decision.reject_reason_text,
        contribution_id=record.id,
    )
