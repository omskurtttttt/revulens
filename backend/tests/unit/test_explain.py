"""Unit tests for the word-level SHAP explainer wrapper."""

from backend.app.ml.explain import DIRECTION_NOTE, WordShapExplainer
from backend.app.ml.stub import StubClassifier


def test_word_shap_explainer_directionality_on_stub() -> None:
    """Verify CG cue words push positive and genuine cue words push negative."""
    clf = StubClassifier()
    explainer = WordShapExplainer(
        predict_proba_fn=clf.predict_proba,
        model_version=clf.model_version,
        max_evals=128,
        seed=42,
    )

    cg_res = explainer.explain("exceptional craftsmanship")
    assert cg_res.direction_note == DIRECTION_NOTE
    assert cg_res.model_version == "stub-v0001"
    cg_by_word = {t.word: t.contribution for t in cg_res.tokens}
    assert cg_by_word["exceptional"] > 0.0
    assert cg_by_word["craftsmanship"] > 0.0

    gen_res = explainer.explain("sulit salamat")
    gen_by_word = {t.word: t.contribution for t in gen_res.tokens}
    assert gen_by_word["sulit"] < 0.0
    assert gen_by_word["salamat"] < 0.0


def test_word_shap_explainer_empty_after_clean() -> None:
    """Verify punctuation-only input returns empty tokens without crashing."""
    clf = StubClassifier()
    explainer = WordShapExplainer(
        predict_proba_fn=clf.predict_proba,
        model_version=clf.model_version,
    )
    res = explainer.explain("!!! ???")
    assert res.tokens == []
    assert res.base_value == 0.5
