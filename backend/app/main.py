"""FastAPI application factory, CORS configuration, and unified error handlers."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.api.routes_classify import router as classify_router
from backend.app.api.routes_contribute import router as contribute_router
from backend.app.api.routes_explain import router as explain_router
from backend.app.api.routes_health import router as health_router
from backend.app.api.schemas import ErrorDetail, ErrorResponse
from backend.app.config import Settings, get_settings
from backend.app.db.session import create_db_engine, create_session_factory, init_db
from backend.app.logging_config import configure_logging, get_logger
from backend.app.ml.serving import ModelProvider

logger = get_logger(__name__)


class AppError(Exception):
    """Application-level error rendered with the unified API error shape."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _error_json(status_code: int, code: str, message: str) -> JSONResponse:
    """Build a JSONResponse matching { 'error': { 'code': ..., 'message': ... } }."""
    payload = ErrorResponse(error=ErrorDetail(code=code, message=message))
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def register_exception_handlers(app: FastAPI) -> None:
    """Attach unified exception handlers that never log request bodies."""

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return _error_json(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        errors = exc.errors()
        first_msg = str(errors[0].get("msg", "Invalid request payload.")) if errors else (
            "Invalid request payload."
        )
        return _error_json(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "VALIDATION_ERROR",
            first_msg,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        return _error_json(
            exc.status_code,
            f"HTTP_{exc.status_code}",
            str(exc.detail),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled exception during request: %s", type(exc).__name__)
        return _error_json(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "INTERNAL_ERROR",
            "An internal server error occurred.",
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the RevuLens FastAPI application."""
    cfg = settings or get_settings()
    configure_logging()

    engine = create_db_engine(cfg.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    provider = ModelProvider(cfg)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        loaded = provider.current()
        logger.info("Startup complete (use_stub=%s, model_loaded=%s)", cfg.use_stub, bool(loaded))
        yield
        engine.dispose()

    app = FastAPI(
        title="RevuLens API",
        version="0.1.0",
        description=(
            "Backend API for RevuLens explainable e-commerce review classification."
        ),
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.db_engine = engine
    app.state.session_factory = session_factory
    app.state.provider = provider

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(classify_router)
    app.include_router(explain_router)
    app.include_router(contribute_router)
    return app


app = create_app()
