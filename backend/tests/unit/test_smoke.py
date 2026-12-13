"""Smoke tests for the RevuLens backend package layout."""

import importlib


def test_backend_packages_importable() -> None:
    """Verify core backend package namespaces exist and import cleanly."""
    for module_name in (
        "backend",
        "backend.app",
        "backend.app.api",
        "backend.app.ml",
        "backend.app.data",
        "backend.app.retrain",
        "backend.app.eval",
        "backend.app.db",
        "backend.scripts",
    ):
        assert importlib.import_module(module_name) is not None
