"""Health and active model metadata endpoints."""

from fastapi import APIRouter, Request, status

from backend.app.api.schemas import HealthResponse, ModelInfoResponse
from backend.app.config import Settings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    """Return service health and whether a classification model is loaded."""
    settings: Settings = request.app.state.settings
    loaded = request.app.state.provider.current()
    classifier = loaded[0] if loaded else None
    model_loaded = classifier is not None
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        use_stub=settings.use_stub,
    )


@router.get("/model-info", response_model=ModelInfoResponse)
def get_model_info(request: Request) -> ModelInfoResponse:
    """Return active model version, encoder name, training date, and metrics summary."""
    from backend.app.main import AppError

    loaded = request.app.state.provider.current()
    classifier = loaded[0] if loaded else None
    if classifier is None:
        raise AppError(
            code="MODEL_NOT_LOADED",
            message="No classification model is currently loaded.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    return ModelInfoResponse(
        model_version=str(getattr(classifier, "model_version", "unknown")),
        encoder_name=str(getattr(classifier, "encoder_name", "unknown")),
        training_date=getattr(classifier, "training_date", None),
        metrics_summary=dict(getattr(classifier, "metrics_summary", {})),
    )
