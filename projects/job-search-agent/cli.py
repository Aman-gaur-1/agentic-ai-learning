from __future__ import annotations

import argparse
from pathlib import Path

from agent import run_agent_search
from dotenv import load_dotenv
from job_search import DATE_OPTIONS

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPOSITORY_ROOT / ".env")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Search current India job listings.")
    parser.add_argument("--role", required=True, help="Role, skills, or search keywords")
    parser.add_argument("--location", default="India", help="Preferred location")
    parser.add_argument(
        "--date-posted",
        choices=tuple(DATE_OPTIONS.values()),
        default="week",
        help="Posting date filter",
    )
    parser.add_argument("--remote-only", action="store_true", help="Return remote listings only")
    parser.add_argument("--limit", type=int, default=10, help="Number of results (1 to 30)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 1 <= args.limit <= 30:
        raise SystemExit("--limit must be between 1 and 30")

    payload, mode = run_agent_search(
        args.role,
        args.location,
        args.date_posted,
        args.remote_only,
        args.limit,
    )
    jobs = payload.get("data", [])
    print(f"Search mode: {mode}")
    print(f"Found {len(jobs)} listing(s).")
    for index, job in enumerate(jobs, start=1):
        print(
            f"\n{index}. {job.get('title', 'Untitled role')} — {job.get('company', 'Unknown company')}"
        )
        print(f"   Location: {job.get('location', 'Not specified')}")
        print(f"   Posted: {job.get('posted_time', 'Unknown')}")
        if job.get("apply_link"):
            print(f"   Apply: {job['apply_link']}")


if __name__ == "__main__":
    main()
