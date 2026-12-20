from __future__ import annotations

import os
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

JSEARCH_URL = "https://api.openwebninja.com/jsearch/search-v2"
COUNTRY_CODE = "in"
MAX_API_PAGES = 6
REQUEST_TIMEOUT = (5, 25)
DATE_OPTIONS = {
    "Today": "today",
    "Last 3 days": "3days",
    "Last week": "week",
    "Last month": "month",
    "Any time": "all",
}


class JobSearchError(RuntimeError):
    """Raised when the job provider cannot return usable search results."""


def safe_url(value: Any) -> str | None:
    """Return an HTTP(S) URL that can safely be rendered as a link."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return value


@lru_cache(maxsize=1)
def get_http_session() -> requests.Session:
    """Create a pooled session with bounded retries for idempotent GETs."""
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=20)
    session = requests.Session()
    session.mount("https://", adapter)
    session.headers.update({"Accept": "application/json"})
    return session


def first_text(*values: Any, default: str = "Not specified") -> str:
    for value in values:
        if value is not None and str(value).strip():
            return str(value).strip()
    return default


def compact_text(value: Any, limit: int = 280) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def build_location(job: dict[str, Any]) -> str:
    direct = first_text(job.get("job_location"), job.get("location"), default="")
    if direct:
        return direct
    parts = [
        str(job[key]).strip()
        for key in ("job_city", "job_state", "job_country")
        if job.get(key) and str(job[key]).strip()
    ]
    return ", ".join(dict.fromkeys(parts)) or "Location not specified"


def build_posted_time(job: dict[str, Any]) -> str:
    relative = first_text(
        job.get("job_posted_at"), job.get("job_posted_human_readable"), default=""
    )
    if relative:
        return relative

    iso_value = first_text(
        job.get("job_posted_at_datetime_utc"), job.get("job_posted_at_date"), default=""
    )
    if iso_value:
        try:
            return datetime.fromisoformat(iso_value.replace("Z", "+00:00")).strftime("%d %b %Y")
        except ValueError:
            return iso_value

    timestamp = job.get("job_posted_at_timestamp")
    try:
        if timestamp:
            return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).strftime("%d %b %Y")
    except (TypeError, ValueError, OSError):
        pass
    return "Posted time unavailable"


def normalize_job(job: dict[str, Any]) -> dict[str, Any]:
    employment_type = first_text(
        job.get("job_employment_type"),
        job.get("employment_type"),
        job.get("job_type"),
        default="",
    )
    if not employment_type:
        employment_types = job.get("job_employment_types", [])
        if isinstance(employment_types, list) and employment_types:
            employment_type = ", ".join(str(item) for item in employment_types)
    employment_type = employment_type or "Not specified"

    arrangement = str(
        first_text(job.get("work_arrangement"), job.get("job_work_arrangement"), default="")
    ).lower()
    remote_value = job.get("job_is_remote", job.get("is_remote", False))
    remote = (
        remote_value is True
        or str(remote_value).lower() == "true"
        or arrangement
        in {
            "remote",
            "work from home",
            "work_from_home",
        }
    )

    apply_link = first_text(
        job.get("job_apply_link"), job.get("apply_link"), job.get("url"), default=""
    )
    if not apply_link:
        options = job.get("apply_options") or job.get("job_apply_options") or []
        if isinstance(options, list):
            for option in options:
                if isinstance(option, dict):
                    apply_link = first_text(
                        option.get("apply_link"), option.get("link"), option.get("url"), default=""
                    )
                    if apply_link:
                        break

    salary_min = job.get("job_min_salary")
    salary_max = job.get("job_max_salary")
    salary_parts = []
    for value in (salary_min, salary_max):
        if isinstance(value, (int, float)):
            salary_parts.append(f"{value:,.0f}")
        elif value not in (None, ""):
            salary_parts.append(str(value))
    salary = " – ".join(salary_parts)
    salary_period = first_text(job.get("job_salary_period"), default="")
    if salary and salary_period:
        salary = f"{salary} / {salary_period}"

    return {
        "id": first_text(job.get("job_id"), apply_link, default=""),
        "title": first_text(job.get("job_title"), job.get("title"), default="Untitled role"),
        "company": first_text(
            job.get("employer_name"),
            job.get("company_name"),
            job.get("company"),
            default="Company not specified",
        ),
        "location": build_location(job),
        "job_type": employment_type,
        "posted_time": build_posted_time(job),
        "apply_link": safe_url(apply_link),
        "remote": remote,
        "platform": first_text(
            job.get("job_publisher"),
            job.get("publisher"),
            job.get("source"),
            default="Job listing",
        ),
        "description": compact_text(
            first_text(job.get("job_description"), job.get("description"), default="")
        ),
        "salary": salary,
    }


def _identity(job: dict[str, Any]) -> str:
    identity = job.get("job_id") or job.get("job_apply_link")
    if identity:
        return str(identity)
    return "|".join(
        str(job.get(key, ""))
        for key in ("job_title", "employer_name", "job_location", "job_posted_at")
    )


def fetch_jobs_from_api(
    query: str,
    country: str,
    date_posted: str,
    work_from_home: bool,
    limit: int,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch up to ``limit`` listings, following JSearch cursors and removing duplicates."""
    api_key = api_key or os.getenv("JSEARCH_API_KEY")
    if not api_key:
        raise JobSearchError("JSEARCH_API_KEY is not configured.")

    jobs: list[dict[str, Any]] = []
    seen_jobs: set[str] = set()
    seen_cursors: set[str] = set()
    cursor: str | None = None

    for _ in range(MAX_API_PAGES):
        params: dict[str, Any] = {
            "query": query,
            "country": country,
            "date_posted": date_posted,
        }
        if work_from_home:
            params["work_from_home"] = "true"
        if cursor:
            params["cursor"] = cursor

        try:
            response = get_http_session().get(
                JSEARCH_URL,
                headers={"X-API-Key": api_key},
                params=params,
                timeout=REQUEST_TIMEOUT,
            )
            if response.status_code == 401:
                raise JobSearchError("JSearch rejected the API key.")
            if response.status_code == 429:
                raise JobSearchError("JSearch rate limit reached. Please try again shortly.")
            response.raise_for_status()
            payload = response.json()
        except JobSearchError:
            raise
        except requests.Timeout as exc:
            raise JobSearchError("Job API timed out. Please retry.") from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            raise JobSearchError(f"Job API returned HTTP {status}.") from exc
        except requests.RequestException as exc:
            raise JobSearchError("Could not reach the job search service.") from exc
        except ValueError as exc:
            raise JobSearchError("Job API returned invalid JSON.") from exc

        if not isinstance(payload, dict) or payload.get("status") != "OK":
            raise JobSearchError("The job API reported an unsuccessful response.")
        data = payload.get("data")
        if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
            raise JobSearchError("Unexpected JSearch response format.")

        for job in data["jobs"]:
            if not isinstance(job, dict):
                continue
            identity = _identity(job)
            if identity not in seen_jobs:
                seen_jobs.add(identity)
                jobs.append(job)
            if len(jobs) >= limit:
                break

        if len(jobs) >= limit:
            break
        next_cursor = data.get("cursor")
        if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor

    return jobs[:limit]


def search_jobs(
    query: str,
    country: str = COUNTRY_CODE,
    date_posted: str = "week",
    work_from_home: bool = False,
    limit: int = 10,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Validate filters, call JSearch, and return normalized provider records."""
    if country != COUNTRY_CODE or date_posted not in DATE_OPTIONS.values():
        raise JobSearchError("Unsupported country or posting-date filter.")
    if not query.strip() or len(query) > 170 or not 1 <= limit <= 30:
        raise JobSearchError("Invalid search query or result limit.")

    raw_jobs = fetch_jobs_from_api(query, country, date_posted, work_from_home, limit, api_key)
    jobs = [normalize_job(job) for job in raw_jobs]
    return {
        "data": jobs,
        "result_count": len(jobs),
        "filters": {
            "query": query,
            "country": country,
            "date_posted": date_posted,
            "work_from_home": work_from_home,
            "limit": limit,
        },
    }
