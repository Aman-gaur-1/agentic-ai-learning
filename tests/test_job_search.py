from __future__ import annotations

from typing import Any

import job_search


class FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.status_code = 200
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.payload


class FakeSession:
    def __init__(self, pages: list[dict[str, Any]]) -> None:
        self.pages = pages
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append(kwargs["params"])
        return FakeResponse(self.pages[len(self.calls) - 1])


def test_normalize_job_handles_provider_fields_and_remote_string() -> None:
    job = job_search.normalize_job(
        {
            "job_id": "abc",
            "job_title": "Python Engineer",
            "employer_name": "Example Co",
            "job_city": "Pune",
            "job_country": "India",
            "job_is_remote": "false",
            "job_employment_types": ["Full-time", "Contract"],
            "job_posted_at_datetime_utc": "2026-12-01T12:00:00Z",
            "job_apply_options": [{"url": "https://jobs.example/apply"}],
        }
    )

    assert job["title"] == "Python Engineer"
    assert job["company"] == "Example Co"
    assert job["location"] == "Pune, India"
    assert job["job_type"] == "Full-time, Contract"
    assert job["remote"] is False
    assert job["apply_link"] == "https://jobs.example/apply"
    assert job["posted_time"] == "01 Dec 2026"


def test_safe_url_accepts_http_and_rejects_unsafe_schemes() -> None:
    assert job_search.safe_url(" https://jobs.example/apply ") == "https://jobs.example/apply"
    assert job_search.safe_url("http://jobs.example") == "http://jobs.example"
    assert job_search.safe_url("javascript:alert(1)") is None
    assert job_search.safe_url("//jobs.example/apply") is None
    assert job_search.safe_url(None) is None


def test_pagination_follows_cursor_and_deduplicates(monkeypatch) -> None:
    session = FakeSession(
        [
            {
                "status": "OK",
                "data": {
                    "jobs": [
                        {"job_id": "1", "job_title": "A"},
                        {"job_id": "2", "job_title": "B"},
                    ],
                    "cursor": "page-2",
                },
            },
            {
                "status": "OK",
                "data": {
                    "jobs": [
                        {"job_id": "2", "job_title": "B duplicate"},
                        {"job_id": "3", "job_title": "C"},
                    ]
                },
            },
        ]
    )
    monkeypatch.setattr(job_search, "get_http_session", lambda: session)

    jobs = job_search.fetch_jobs_from_api(
        "Python in Pune", "in", "week", False, 3, api_key="test-key"
    )

    assert [job["job_id"] for job in jobs] == ["1", "2", "3"]
    assert len(session.calls) == 2
    assert session.calls[1]["cursor"] == "page-2"


def test_search_jobs_rejects_unsupported_filters() -> None:
    try:
        job_search.search_jobs("Data Analyst", country="us", api_key="test-key")
    except job_search.JobSearchError as exc:
        assert "Unsupported" in str(exc)
    else:
        raise AssertionError("unsupported country should be rejected")
