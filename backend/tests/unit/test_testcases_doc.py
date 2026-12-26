"""Traceability test ensuring docs/testcases.md covers TC-01 to TC-13 with valid paths."""

import re
from pathlib import Path

TESTCASES_DOC = Path("docs/testcases.md")
_PATH_RE = re.compile(r"`((?:backend/tests|extension/tests)/[^`:]+\.(?:py|js))`?")


def test_all_thesis_test_cases_present_and_paths_exist() -> None:
    """Verify TC-01 through TC-13 are documented and reference real test files."""
    content = TESTCASES_DOC.read_text(encoding="utf-8")

    for num in range(1, 14):
        tc_id = f"TC-{num:02d}"
        assert tc_id in content, f"Missing {tc_id} in {TESTCASES_DOC}"

    referenced_paths = set(_PATH_RE.findall(content))
    assert len(referenced_paths) >= 10
    for rel_path in sorted(referenced_paths):
        assert Path(rel_path).exists(), f"Referenced test file does not exist: {rel_path}"

    assert "ISO/IEC 25010:2023" in content
    assert "5-point Likert" in content
