"""Dataset record schemas and column contracts for RevuLens."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

LABEL_GENUINE: Literal[0] = 0
LABEL_COMPUTER_GENERATED: Literal[1] = 1

COLLECTOR_COLUMNS: tuple[str, ...] = (
    "text",
    "rating",
    "category",
    "platform",
    "language",
    "product_id",
)

MERGED_COLUMNS: tuple[str, ...] = (
    "text",
    "rating",
    "category",
    "platform",
    "language",
    "product_id",
    "label",
    "source",
    "batch_id",
)

LocalLanguage = Literal["Filipino", "Taglish"]
DatasetLanguage = Literal["en", "Filipino", "Taglish"]
DataSource = Literal["collected", "generated", "benchmark", "contribution"]

_PLATFORM_ALIASES: dict[str, str] = {
    "shopee": "shopee",
    "lazada": "lazada",
    "tiktok": "tiktok",
    "tiktok shop": "tiktok",
    "amazon": "amazon",
    "other": "other",
}


def _require_non_empty(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty.")
    return stripped


def normalize_platform(value: str) -> str:
    """Normalize known platform names to lowercase identifiers."""
    key = value.strip().lower()
    if key in _PLATFORM_ALIASES:
        return _PLATFORM_ALIASES[key]
    raise ValueError(f"Unsupported platform value: {value!r}")


class CollectorRecord(BaseModel):
    """Schema for the 6-column CSV exported by revulens-collector."""

    text: str
    rating: int = Field(..., ge=1, le=5)
    category: str
    platform: str
    language: LocalLanguage
    product_id: str

    @field_validator("text", "category", "product_id")
    @classmethod
    def check_non_empty(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "field")
        return _require_non_empty(value, str(field_name))

    @field_validator("platform")
    @classmethod
    def check_platform(cls, value: str) -> str:
        normalized = normalize_platform(value)
        if normalized not in {"shopee", "lazada", "tiktok", "other"}:
            raise ValueError(
                f"Local collector platform must be shopee/lazada/tiktok/other, got {value!r}"
            )
        return normalized


class DatasetRecord(BaseModel):
    """Schema for the 9-column merged dataset used for splitting and training."""

    text: str
    rating: int = Field(..., ge=1, le=5)
    category: str
    platform: str
    language: DatasetLanguage
    product_id: str
    label: Literal[0, 1]
    source: DataSource
    batch_id: str | None = None

    @field_validator("text", "category", "product_id")
    @classmethod
    def check_non_empty(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "field")
        return _require_non_empty(value, str(field_name))

    @field_validator("platform")
    @classmethod
    def check_platform(cls, value: str) -> str:
        return normalize_platform(value)

    @model_validator(mode="after")
    def check_generated_has_batch_id(self) -> "DatasetRecord":
        if self.source == "generated" and (self.batch_id is None or not self.batch_id.strip()):
            raise ValueError("Generated records must include a non-empty batch_id.")
        return self
