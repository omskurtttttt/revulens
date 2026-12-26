"""Explainability endpoint for POST /explain using word-level SHAP."""

from fastapi import APIRouter, Request, status

from backend.app.api.schemas import ExplainRequest, ExplainResponse, TokenContribution
from backend.app.config import Settings

router = APIRouter(tags=["explain"])


@router.post("/explain", response_model=ExplainResponse)
def explain_review(request: Request, payload: ExplainRequest) -> ExplainResponse:
    """Return word-level SHAP contributions without storing or logging review text."""
    from backend.app.main import AppError

    loaded = request.app.state.provider.current()
    explainer = loaded[1] if loaded else None
    if explainer is None:
        raise AppError(
            code="MODEL_NOT_LOADED",
            message="No classification model is currently loaded.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    settings: Settings = request.app.state.settings
    result = explainer.explain(payload.text, max_words=settings.max_words)
    return ExplainResponse(
        tokens=[
            TokenContribution(word=item.word, contribution=item.contribution)
            for item in result.tokens
        ],
        base_value=result.base_value,
        direction_note=result.direction_note,
        model_version=result.model_version,
    )
