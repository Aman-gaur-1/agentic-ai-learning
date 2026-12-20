from __future__ import annotations

import json
import os
from typing import Any

from job_search import COUNTRY_CODE, JobSearchError, search_jobs
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_groq import ChatGroq

GROQ_MODEL = "openai/gpt-oss-120b"


@tool(return_direct=True)
def search_jobs_tool(
    query: str,
    country: str = COUNTRY_CODE,
    date_posted: str = "week",
    work_from_home: bool = False,
    limit: int = 10,
) -> dict[str, Any]:
    """Search current India job listings using the exact supplied filters."""
    return search_jobs(query, country, date_posted, work_from_home, limit)


def get_job_agent():
    """Create the small single-tool Groq agent used by the primary project."""
    if not os.getenv("GROQ_API_KEY"):
        raise JobSearchError("GROQ_API_KEY is not configured.")
    model = ChatGroq(model=GROQ_MODEL, temperature=0, max_tokens=500)
    return create_agent(
        model=model,
        tools=[search_jobs_tool],
        system_prompt=(
            "You are a job-search agent. Call search_jobs_tool exactly once with the "
            "filter values in the user request. Do not alter the filters or invent listings."
        ),
    )


def _tool_payload(messages: list[Any]) -> dict[str, Any] | None:
    for message in reversed(messages):
        if not isinstance(message, ToolMessage) or message.name != "search_jobs_tool":
            continue
        content = message.content
        if isinstance(content, dict):
            payload = content
        else:
            try:
                payload = json.loads(content)
            except (TypeError, ValueError):
                continue
        if isinstance(payload, dict):
            return payload
    return None


def run_agent_search(
    role: str,
    location: str,
    date_posted: str,
    remote_only: bool,
    limit: int,
) -> tuple[dict[str, Any], str]:
    """Try the agent path, then reliably fall back to direct JSearch."""
    query = f"{role.strip()} in {location.strip()}"
    filters = {
        "query": query,
        "country": COUNTRY_CODE,
        "date_posted": date_posted,
        "work_from_home": remote_only,
        "limit": limit,
    }

    if os.getenv("GROQ_API_KEY"):
        try:
            result = get_job_agent().invoke(
                {
                    "messages": [
                        HumanMessage(
                            content="Search with these exact filters: " + json.dumps(filters)
                        )
                    ]
                },
                config={"recursion_limit": 8},
            )
            payload = _tool_payload(result.get("messages", []))
            if payload and payload.get("filters") == filters:
                return payload, "AI agent"
        except Exception:
            # The API fallback below keeps search usable when the optional model is unavailable.
            pass

    payload = search_jobs(
        query=query,
        country=COUNTRY_CODE,
        date_posted=date_posted,
        work_from_home=remote_only,
        limit=limit,
    )
    mode = "Direct API" if not os.getenv("GROQ_API_KEY") else "Direct API fallback"
    return payload, mode
