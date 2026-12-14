"""Application configuration loaded from YAML defaults and environment variables."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"


def _load_yaml_defaults(config_path: Path) -> dict[str, Any]:
    """Read nested YAML defaults and flatten them into Settings field names."""
    if not config_path.exists():
        return {}
    raw: Any = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}

    app_cfg = raw.get("app", {}) or {}
    model_cfg = raw.get("model", {}) or {}
    paths_cfg = raw.get("paths", {}) or {}
    retrain_cfg = raw.get("retrain", {}) or {}
    ext_cfg = raw.get("extension", {}) or {}

    mapped: dict[str, Any] = {
        "app_env": app_cfg.get("env"),
        "use_stub": app_cfg.get("use_stub"),
        "api_host": app_cfg.get("host"),
        "api_port": app_cfg.get("port"),
        "cors_origins": app_cfg.get("cors_origins"),
        "encoder_name": model_cfg.get("encoder_name"),
        "cutoff": model_cfg.get("cutoff"),
        "low_confidence_half_width": model_cfg.get("low_confidence_half_width"),
        "max_words": model_cfg.get("max_words"),
        "random_seed": model_cfg.get("random_seed"),
        "svm_c": model_cfg.get("svm_c"),
        "models_dir": paths_cfg.get("models_dir"),
        "data_dir": paths_cfg.get("data_dir"),
        "acceptance_config_path": paths_cfg.get("acceptance_config"),
        "database_url": paths_cfg.get("database_url"),
        "retrain_min_eligible": retrain_cfg.get("min_eligible"),
        "monitoring_min_per_class": retrain_cfg.get("monitoring_min_per_class"),
        "fetch_timeout_ms": ext_cfg.get("fetch_timeout_ms"),
    }
    return {k: v for k, v in mapped.items() if v is not None}


class Settings(BaseSettings):
    """Runtime settings for RevuLens backend, ML pipeline, and retraining."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    config_path: Path = Field(default=DEFAULT_CONFIG_PATH)
    acceptance_config_path: Path = Field(default=REPO_ROOT / "config" / "acceptance.yaml")

    app_env: str = "development"
    use_stub: bool = True
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8000"])

    encoder_name: str = "distilbert-base-multilingual-cased"
    cutoff: float = 0.50
    low_confidence_half_width: float = 0.10
    max_words: int = 256
    random_seed: int = 42
    svm_c: float = 1.0

    models_dir: Path = Field(default=Path("backend/models"))
    data_dir: Path = Field(default=Path("backend/data"))
    database_url: str = "sqlite:///backend/data/revulens.db"

    retrain_min_eligible: int = 100
    monitoring_min_per_class: int = 200
    fetch_timeout_ms: int = 10000

    @classmethod
    def from_yaml_and_env(cls, config_path: Path | None = None) -> "Settings":
        """Build Settings using YAML defaults overridden by environment variables."""
        resolved_path = config_path or Path(os.getenv("CONFIG_PATH", str(DEFAULT_CONFIG_PATH)))
        if not resolved_path.is_absolute():
            resolved_path = REPO_ROOT / resolved_path
        yaml_defaults = _load_yaml_defaults(resolved_path)
        yaml_defaults["config_path"] = resolved_path
        # Environment variables and .env take precedence over YAML defaults.
        env_only = cls()
        merged: dict[str, Any] = dict(yaml_defaults)
        for field_name in cls.model_fields:
            if field_name in env_only.model_fields_set:
                merged[field_name] = getattr(env_only, field_name)
        return cls(**merged)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings.from_yaml_and_env()
