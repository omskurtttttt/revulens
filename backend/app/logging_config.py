"""Privacy-safe logging configuration that never logs request bodies or review text."""

import logging
import sys
from typing import Any

REDACTED_KEYS = frozenset({"text", "review_text", "body", "payload", "selected_text"})
_REDACTED_PLACEHOLDER = "[REDACTED]"


class PrivacyRedactionFilter(logging.Filter):
    """Strip or redact sensitive review-text attributes from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        for key in REDACTED_KEYS:
            if hasattr(record, key):
                setattr(record, key, _REDACTED_PLACEHOLDER)
        if isinstance(record.args, dict):
            record.args = {
                k: (_REDACTED_PLACEHOLDER if str(k).lower() in REDACTED_KEYS else v)
                for k, v in record.args.items()
            }
        return True


def redact_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of a mapping with review-text keys redacted."""
    return {
        k: (_REDACTED_PLACEHOLDER if k.lower() in REDACTED_KEYS else v)
        for k, v in data.items()
    }


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging with privacy filtering and plain formatting."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    handler.addFilter(PrivacyRedactionFilter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(numeric_level)
    root_logger.addHandler(handler)

    # Keep third-party access logs quiet on request details.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a logger attached to the configured privacy-safe root handler."""
    return logging.getLogger(name)
