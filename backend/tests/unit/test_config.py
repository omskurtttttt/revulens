"""Unit tests for Settings loading and privacy-safe logging."""

import logging
from pathlib import Path

from _pytest.logging import LogCaptureFixture
from _pytest.monkeypatch import MonkeyPatch

from backend.app.config import Settings, get_settings
from backend.app.logging_config import PrivacyRedactionFilter, configure_logging, redact_dict


def test_settings_load_yaml_defaults(monkeypatch: MonkeyPatch) -> None:
    """Verify Settings reads defaults from config/default.yaml."""
    for env_key in ("USE_STUB", "MAX_WORDS", "ENCODER_NAME", "LOW_CONFIDENCE_HALF_WIDTH"):
        monkeypatch.delenv(env_key, raising=False)
    get_settings.cache_clear()
    settings = Settings.from_yaml_and_env()
    assert settings.use_stub is True
    assert settings.encoder_name == "distilbert-base-multilingual-cased"
    assert settings.cutoff == 0.50
    assert settings.max_words == 256
    assert settings.low_confidence_half_width == 0.10


def test_env_overrides_yaml_defaults(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    """Verify environment variables override values from YAML config."""
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        "app:\n  use_stub: true\nmodel:\n  max_words: 256\n  encoder_name: yaml-encoder\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("USE_STUB", "false")
    monkeypatch.setenv("MAX_WORDS", "128")
    monkeypatch.setenv("ENCODER_NAME", "env-encoder")

    settings = Settings.from_yaml_and_env(config_path=custom_yaml)
    assert settings.use_stub is False
    assert settings.max_words == 128
    assert settings.encoder_name == "env-encoder"


def test_privacy_redaction_filter_masks_review_text(caplog: LogCaptureFixture) -> None:
    """Verify log records redact sensitive review text fields."""
    logger = logging.getLogger("revulens.test")
    redaction_filter = PrivacyRedactionFilter()
    logger.addFilter(redaction_filter)
    try:
        with caplog.at_level(logging.INFO, logger="revulens.test"):
            logger.info("request handled", extra={"text": "secret review text", "status": 200})
    finally:
        logger.removeFilter(redaction_filter)

    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.__dict__["text"] == "[REDACTED]"
    assert record.__dict__["status"] == 200


def test_configure_logging_attaches_privacy_filter() -> None:
    """Verify configure_logging installs a handler with PrivacyRedactionFilter."""
    configure_logging("INFO")
    root_logger = logging.getLogger()
    assert len(root_logger.handlers) == 1
    assert any(isinstance(f, PrivacyRedactionFilter) for f in root_logger.handlers[0].filters)


def test_redact_dict_masks_sensitive_keys() -> None:
    """Verify redact_dict replaces sensitive keys while keeping safe metadata."""
    cleaned = redact_dict({"text": "sensitive", "body": "raw", "model_version": "v0001"})
    assert cleaned["text"] == "[REDACTED]"
    assert cleaned["body"] == "[REDACTED]"
    assert cleaned["model_version"] == "v0001"
