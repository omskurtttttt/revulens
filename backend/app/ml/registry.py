"""File-backed model version registry managing active pointer and rollback."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.app.ml.pipeline import METADATA_FILE_NAME

ACTIVE_POINTER_NAME = "active.json"
_VERSION_NUM_RE = re.compile(r"^v(\d+)$")


@dataclass(frozen=True)
class RegisteredVersion:
    """Summary of a registered model version directory."""

    version: str
    artifact_dir: Path
    encoder_name: str
    training_date: str | None
    metadata: dict[str, Any]


class ModelRegistry:
    """Tracks versioned model artifacts, the active pointer, and rollback history."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.pointer_path = models_dir / ACTIVE_POINTER_NAME

    def _read_pointer(self) -> dict[str, Any]:
        if not self.pointer_path.exists():
            return {"active": None, "history": []}
        raw: Any = json.loads(self.pointer_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {"active": None, "history": []}
        history = raw.get("history")
        return {
            "active": raw.get("active"),
            "history": list(history) if isinstance(history, list) else [],
        }

    def _write_pointer(self, active: str | None, history: list[str]) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        payload = {"active": active, "history": history}
        self.pointer_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def version_dir(self, version: str) -> Path:
        """Return the directory path for a given version name."""
        return self.models_dir / version

    def get_version(self, version: str) -> RegisteredVersion:
        """Read metadata for a registered version directory."""
        vdir = self.version_dir(version)
        meta_path = vdir / METADATA_FILE_NAME
        if not meta_path.exists():
            raise FileNotFoundError(f"Model version '{version}' metadata not found at {meta_path}")
        meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        return RegisteredVersion(
            version=str(meta.get("model_version", version)),
            artifact_dir=vdir,
            encoder_name=str(meta.get("encoder_name", "unknown")),
            training_date=meta.get("training_date"),
            metadata=meta,
        )

    def list_versions(self) -> list[str]:
        """List all registered version directory names containing metadata.json."""
        if not self.models_dir.exists():
            return []
        versions = [
            entry.name
            for entry in self.models_dir.iterdir()
            if entry.is_dir() and (entry / METADATA_FILE_NAME).exists()
        ]
        return sorted(versions)

    def next_version_name(self) -> str:
        """Generate the next sequential version label (e.g. v0001 -> v0002)."""
        max_num = 0
        for name in self.list_versions():
            match = _VERSION_NUM_RE.match(name)
            if match:
                max_num = max(max_num, int(match.group(1)))
        return f"v{max_num + 1:04d}"

    def get_active(self) -> RegisteredVersion | None:
        """Return the currently active model version, or None if unset."""
        pointer = self._read_pointer()
        active_name = pointer.get("active")
        if not active_name or not isinstance(active_name, str):
            return None
        return self.get_version(active_name)

    def set_active(self, version: str) -> RegisteredVersion:
        """Switch the active pointer to an existing version, recording the previous one."""
        target = self.get_version(version)
        pointer = self._read_pointer()
        current = pointer.get("active")
        history: list[str] = pointer.get("history", [])
        if isinstance(current, str) and current != version:
            history.append(current)
        self._write_pointer(active=version, history=history)
        return target

    def rollback(self, target_version: str | None = None) -> RegisteredVersion:
        """Roll back the active pointer to the previous version or a specified version."""
        pointer = self._read_pointer()
        history: list[str] = pointer.get("history", [])

        if target_version is not None:
            restored = self.get_version(target_version)
            self._write_pointer(active=target_version, history=history)
            return restored

        if not history:
            raise RuntimeError("No previous model version available in history to roll back to.")
        previous = history.pop()
        restored = self.get_version(previous)
        self._write_pointer(active=previous, history=history)
        return restored
