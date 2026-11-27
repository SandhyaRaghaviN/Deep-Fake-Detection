"""Smoke tests: every page of the research app renders without raising (headless AppTest)."""
from __future__ import annotations

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

from research import config  # noqa: E402

APP = config.ROOT / "app.py"

PAGES = ["Research Dashboard", "Single Image Detection", "Proposed Method (Fusion)", "Image Degradation", "Preprocessing Comparison",
         "Model Comparison", "Robustness Analysis", "Dataset Analysis", "Research Results"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title[0].value
