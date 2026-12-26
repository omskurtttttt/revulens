"""Classification endpoint for POST /classify."""

from typing import cast

from fastapi import APIRouter, Request, status

from backend.app.api.schemas import ClassifyRequest, ClassifyResponse, PredictionLabel
from backend.app.config import Settings

router = APIRouter(tags=["classify"])


@router.post("/classify", response_model=ClassifyResponse)
def classify_review(request: Request, payload: ClassifyRequest) -> ClassifyResponse:
    """Classify a selected review text without storing or logging its content."""
    from backend.app.main import AppError

    loaded = request.app.state.provider.current()
    classifier = loaded[0] if loaded else None
    if classifier is None:
        raise AppError(
            code="MODEL_NOT_LOADED",
            message="No classification model is currently loaded.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    settings: Settings = request.app.state.settings
    result = classifier.classify(
        payload.text,
        cutoff=settings.cutoff,
        low_confidence_half_width=settings.low_confidence_half_width,
        max_words=settings.max_words,
    )
    return ClassifyResponse(
        label=cast(PredictionLabel, result.label),
        probability_cg=result.probability_cg,
        confidence=result.confidence,
        low_confidence=result.low_confidence,
        model_version=result.model_version,
        truncated=result.truncated,
        language=result.language,
    )
