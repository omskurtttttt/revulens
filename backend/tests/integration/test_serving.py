"""The API serves the active registry version and follows the active pointer."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.ml.registry import ModelRegistry
from backend.scripts.train import main as train

FIXTURE_PATH = Path("backend/tests/fixtures/synthetic_reviews.csv")


def _train(models_dir: Path, version: str) -> None:
    train(
        [
            "--train-csv", str(FIXTURE_PATH),
            "--output-dir", str(models_dir / version),
            "--model-version", version,
            "--use-stub",
            "--activate",
        ]
    )


def test_api_serves_active_version_and_reloads(tmp_path: Path) -> None:
    """A trained model is served, and a new active version is used without a restart."""
    models_dir = tmp_path / "models"
    settings = Settings(
        use_stub=False,
        models_dir=models_dir,
        database_url=f"sqlite:///{(tmp_path / 'api.db').as_posix()}",
    )
    app = create_app(settings)
    text = {"text": "Maayos naman ang item at mabilis dumating, salamat po."}
    with TestClient(app) as client:
        assert client.post("/classify", json=text).status_code == 503

        _train(models_dir, "v0001")
        assert client.post("/classify", json=text).json()["model_version"] == "v0001"
        assert client.post("/explain", json=text).json()["model_version"] == "v0001"

        _train(models_dir, "v0002")
        assert client.get("/model-info").json()["model_version"] == "v0002"

        ModelRegistry(models_dir).rollback()
        assert client.post("/classify", json=text).json()["model_version"] == "v0001"
