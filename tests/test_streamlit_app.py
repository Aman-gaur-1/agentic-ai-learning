from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_primary_job_search_app_renders_without_credentials() -> None:
    app = AppTest.from_file(str(REPOSITORY_ROOT / "projects/job-search-agent/app.py")).run()

    assert not app.exception
    assert app.radio[0].value == "Dashboard"
    assert {widget.value for widget in app.text_input} >= {"India", "Data Analyst"}
