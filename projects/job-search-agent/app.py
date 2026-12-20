from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any

import streamlit as st
from agent import run_agent_search
from dotenv import load_dotenv
from job_search import DATE_OPTIONS, JobSearchError, safe_url

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPOSITORY_ROOT / ".env")

st.set_page_config(
    page_title="ConsoleFlare Jobs",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)


class AppConfigurationError(RuntimeError):
    """Raised when required app configuration is missing."""


def read_secret(name: str) -> str | None:
    """Read Streamlit Secrets first, then the repository-root .env file."""
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    value = value or os.getenv(name)
    return str(value).strip() if value else None


def configure_credentials() -> None:
    api_key = read_secret("JSEARCH_API_KEY")
    if not api_key:
        raise AppConfigurationError(
            "JSEARCH_API_KEY is missing. Add it to the repository-root .env file "
            "or Streamlit Secrets."
        )
    os.environ["JSEARCH_API_KEY"] = api_key

    groq_key = read_secret("GROQ_API_KEY")
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key


def validate(role: str, location: str, limit: int) -> list[str]:
    errors = []
    if len(role.strip()) < 2:
        errors.append("Enter a valid job role.")
    if len(role.strip()) > 80:
        errors.append("Keep the job role under 80 characters.")
    if len(location.strip()) < 2:
        errors.append("Enter a valid location.")
    if len(location.strip()) > 80:
        errors.append("Keep the location under 80 characters.")
    if not 1 <= limit <= 30:
        errors.append("Choose between 1 and 30 results.")
    return errors


def generate_overview(jobs: list[dict[str, Any]], role: str, location: str) -> str:
    if not jobs:
        return (
            f"No matching {role} roles were returned for {location}. Try a broader "
            "location, a wider date range, or disable the remote-only filter."
        )
    companies = {job.get("company") for job in jobs if job.get("company")}
    remote_count = sum(bool(job.get("remote")) for job in jobs)
    locations = list(dict.fromkeys(job.get("location") for job in jobs if job.get("location")))
    location_text = ", ".join(locations[:3]) if locations else location
    return (
        f"Found {len(jobs)} {role} roles across {location_text}. The results include "
        f"{len(companies)} companies and {remote_count} remote role(s). Review the "
        "job cards and open the application link for the most relevant opportunities."
    )


def render_html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def inject_css() -> None:
    render_html(
        """
<style>
:root { color-scheme: light; --ink:#202633; --muted:#667085; --line:#e0e3e9; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:#f3f4f7; color:var(--ink); }
.stApp { font-family: Arial, Helvetica, sans-serif; }
[data-testid="stHeader"] { background:#fff; border-bottom:1px solid var(--line); }
[data-testid="stMainBlockContainer"] { max-width:1500px; padding:4.15rem 1.7rem 2rem; }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
[data-testid="stSidebarContent"] { background:#fff; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label p, [data-testid="stWidgetLabel"] p { color:var(--ink)!important; }
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding:1rem 1rem 1.5rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:.65rem; }
.cf-brand { background:#df2029; color:#fff; padding:1.1rem .9rem; display:flex; align-items:center; gap:.7rem; margin-bottom:.75rem; }
.cf-logo { width:35px; height:35px; background:#fff; color:#df2029; display:grid; place-items:center; font-size:15px; font-weight:800; border-radius:3px; }
.cf-brand strong { display:block; font-size:20px; letter-spacing:-.5px; line-height:1.15; }
.cf-brand small { font-size:11px; color:#fff; opacity:.9; }
.cf-nav-label { font-size:10px; letter-spacing:1.1px; font-weight:700; color:#697384; margin:.65rem 0 .2rem; text-transform:uppercase; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding:.55rem .55rem; border-radius:4px; width:100%; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#fce8e9; border-left:3px solid #df2029; }
.cf-top { display:flex; justify-content:space-between; align-items:center; gap:12px; padding:12px 16px; background:#fff; border:1px solid var(--line); border-radius:4px; margin-bottom:16px; }
.cf-crumb { color:#697384; font-size:12px; } .cf-crumb strong { color:var(--ink); }
.cf-account { display:flex; align-items:center; gap:8px; color:#394151; font-size:12px; font-weight:600; }
.cf-avatar { width:30px; height:30px; border-radius:50%; display:grid; place-items:center; background:#eceef2; color:#414a59; font-size:11px; font-weight:bold; }
.cf-title { margin:0 0 3px; font-size:27px; line-height:1.2; font-weight:750; letter-spacing:-.5px; color:#202633; }
.cf-subtitle { color:var(--muted); margin:0 0 15px; font-size:14px; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color:var(--line)!important; border-radius:5px!important; background:#fff!important; }
[data-baseweb="input"] > div, [data-baseweb="select"] > div { background:#fff!important; border-color:#d5d9e1!important; border-radius:4px!important; }
[data-baseweb="input"] input, [data-baseweb="select"] span { color:#202633!important; }
[data-testid="stFormSubmitButton"] button, .stButton button { min-height:2.55rem; border-radius:4px!important; font-weight:600; }
[data-testid="stFormSubmitButton"] button[kind="primary"], button[data-testid="stBaseButton-primary"] { background:#df2029!important; color:white!important; border:1px solid #df2029!important; }
[data-testid="stSidebar"] button { background:#fff; color:#394151; border:1px solid #d5d9e1; }
.cf-panel { border:1px solid var(--line); background:#fff; border-radius:4px; padding:15px 17px; min-height:100%; }
.cf-panel-title { color:var(--ink); font-size:15px; font-weight:700; margin:0 0 10px; }
.cf-metric { min-height:109px; padding:13px 15px; color:#fff; border-radius:4px; position:relative; }
.cf-metric-value { font-size:29px; line-height:1.25; font-weight:700; margin-top:6px; }
.cf-metric-label { font-size:13px; font-weight:500; margin-top:3px; }
.cf-metric-icon { display:inline-grid; place-items:center; height:26px; width:26px; font-size:15px; border:1px solid #ffffff90; border-radius:4px; }
.cf-metric-indigo { background:#454e95; } .cf-metric-purple { background:#802299; }
.cf-metric-red { background:#e5252a; } .cf-metric-gold { background:#e7b114; color:#202633; }
.cf-metric-gold .cf-metric-icon { border-color:#20263355; }
.cf-caption { font-size:11px; color:var(--muted); margin-top:8px; }
.cf-bars { display:grid; gap:10px; margin-top:8px; }
.cf-bar-label { display:flex; justify-content:space-between; font-size:12px; color:#4b5563; margin-bottom:4px; gap:8px; }
.cf-track { height:10px; background:#eef0f3; border-radius:2px; overflow:hidden; } .cf-fill { height:100%; border-radius:2px; }
.cf-summary { background:#fff; color:#4b5563; border:1px solid var(--line); border-left:3px solid #df2029; padding:11px 14px; border-radius:3px; font-size:13px; line-height:1.55; }
.cf-list-header { display:flex; justify-content:space-between; align-items:center; margin:12px 0 0; }
.cf-list-header strong { font-size:18px; color:var(--ink); } .cf-list-header span { font-size:12px; color:var(--muted); }
.job-card { background:#fff; border:1px solid var(--line); border-radius:4px; padding:15px 17px; margin:0 0 12px; }
.job-card-top { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; }
.cf-job-ident { display:flex; align-items:flex-start; gap:12px; min-width:0; }
.cf-company-logo { width:42px; height:42px; flex:0 0 42px; display:grid; place-items:center; background:#f1f2f5; border:1px solid #e4e7ec; border-radius:5px; color:#4e5668; font-weight:700; font-size:15px; }
.job-title { color:#202633; font-size:17px; font-weight:700; overflow-wrap:anywhere; }
.company-name { color:#586274; margin-top:2px; font-size:13px; }
.chip-row { display:flex; flex-wrap:wrap; justify-content:flex-end; gap:5px; }
.type-chip,.remote-chip,.salary-chip { font-size:11px; font-weight:600; border-radius:3px; padding:4px 7px; color:#475467; background:#f3f4f7; border:1px solid #e4e7ec; }
.remote-chip { background:#e6f5ea; color:#236638; border-color:#d0ead6; } .salary-chip { background:#fff7e4; color:#815b10; border-color:#f3e3b3; }
.job-meta { display:flex; flex-wrap:wrap; gap:6px 18px; margin:11px 0 7px; color:#667085; font-size:12px; }
.job-description { font-size:13px; line-height:1.55; margin:8px 0 12px; color:#4b5563; overflow-wrap:anywhere; }
.job-card-footer { display:flex; justify-content:space-between; align-items:center; gap:10px; border-top:1px solid #eef0f3; padding-top:10px; }
.platform-label { color:var(--muted); font-size:11px; }
.apply-btn,.apply-disabled { display:inline-block; font-size:12px; font-weight:600; border-radius:4px; padding:8px 13px; text-decoration:none!important; }
.apply-btn { background:#df2029; color:#fff!important; } .apply-btn:hover { background:#ba1921; }
.apply-disabled { color:#747d89; background:#f3f4f7; }
.empty-state { padding:30px 16px; text-align:center; color:#667085; border:1px dashed #c9ced8; background:#fff; border-radius:4px; font-size:13px; }
.empty-state strong { color:#303746; font-size:15px; } .footer { color:#667085; border-top:1px solid var(--line); padding-top:13px; margin-top:18px; font-size:11px; }
@media(max-width:768px) { [data-testid="stMainBlockContainer"] { padding:4rem .8rem 1rem; } .cf-title { font-size:23px; } .cf-top,.job-card-top { flex-wrap:wrap; } .chip-row { justify-content:flex-start; } .job-card-footer { flex-wrap:wrap; } }
</style>
"""
    )


def render_metric(label: str, value: str, tone: str, icon: str) -> None:
    render_html(
        f'<div class="cf-metric cf-metric-{tone}"><span class="cf-metric-icon">'
        f'{html.escape(icon)}</span><div class="cf-metric-value">{html.escape(value)}</div>'
        f'<div class="cf-metric-label">{html.escape(label)}</div></div>'
    )


def render_breakdown(jobs: list[dict[str, Any]], searched: bool) -> None:
    counts: dict[str, int] = {}
    for job in jobs:
        kind = str(job.get("job_type") or "Not specified")
        counts[kind] = counts.get(kind, 0) + 1
    colors = ["#e5252a", "#2874c5", "#258345", "#e7b114", "#802299"]
    bars = []
    for index, (kind, count) in enumerate(
        sorted(counts.items(), key=lambda item: -item[1])[: len(colors)]
    ):
        width = round(count / len(jobs) * 100)
        bars.append(
            f'<div><div class="cf-bar-label"><span>{html.escape(kind)}</span>'
            f'<strong>{count}</strong></div><div class="cf-track"><div class="cf-fill" '
            f'style="width:{width}%;background:{colors[index]}"></div></div></div>'
        )
    empty = (
        "No listings in this search." if searched else "Run a search to see the job-type breakdown."
    )
    content = "".join(bars) if bars else f'<div class="cf-caption">{empty}</div>'
    render_html(
        '<div class="cf-panel"><div class="cf-panel-title">Employment breakdown</div>'
        f'<div class="cf-bars">{content}</div><div class="cf-caption">Based on returned '
        "listings, not the overall job market.</div></div>"
    )


def render_job_card(job: dict[str, Any]) -> None:
    def text(key: str, default: str) -> str:
        return html.escape(str(job.get(key) or default))

    title = text("title", "Untitled role")
    company_value = str(job.get("company") or "Job listing")
    company = html.escape(company_value)
    initials = html.escape("".join(part[0].upper() for part in company_value.split()[:2]))
    location = text("location", "Location not specified")
    job_type = text("job_type", "Not specified")
    posted = text("posted_time", "Posted time unavailable")
    platform = text("platform", "Job listing")
    description = text("description", "Open the listing to view the complete job description.")
    salary = text("salary", "")
    url = safe_url(job.get("apply_link"))
    remote_badge = '<span class="remote-chip">Remote</span>' if job.get("remote") else ""
    salary_chip = f'<span class="salary-chip">{salary}</span>' if salary else ""
    action = (
        f'<a class="apply-btn" href="{html.escape(url, quote=True)}" target="_blank" '
        'rel="noopener noreferrer">Apply now ↗</a>'
        if url
        else '<span class="apply-disabled">Link unavailable</span>'
    )
    render_html(
        f'<article class="job-card"><div class="job-card-top"><div class="cf-job-ident">'
        f'<span class="cf-company-logo">{initials}</span><div><div class="job-title">{title}'
        f'</div><div class="company-name">{company}</div></div></div><div class="chip-row">'
        f'<span class="type-chip">{job_type}</span>{remote_badge}{salary_chip}</div></div>'
        f'<div class="job-meta"><span>Location: {location}</span><span>Posted: {posted}</span>'
        f'<span>Source: {platform}</span></div><p class="job-description">{description}</p>'
        f'<div class="job-card-footer"><span class="platform-label">Listed on {platform}'
        f"</span>{action}</div></article>"
    )


def main() -> None:
    if "jobs" not in st.session_state:
        st.session_state.jobs = []
        st.session_state.last_search = None
        st.session_state.search_error = None
        st.session_state.search_mode = None

    inject_css()
    with st.sidebar:
        render_html(
            '<div class="cf-brand"><span class="cf-logo">CF</span><div><strong>'
            "ConsoleFlare</strong><small>Jobs workspace</small></div></div>"
        )
        render_html('<div class="cf-nav-label">Workspace</div>')
        page = st.radio("Navigation", ["Dashboard", "Job listings"], label_visibility="collapsed")
        st.divider()
        render_html('<div class="cf-nav-label">Search filters</div>')
        location = st.text_input("Preferred location", value="India", max_chars=80)
        date_label = st.selectbox("Posted", list(DATE_OPTIONS), index=2)
        remote_only = st.checkbox("Remote jobs only", value=False)
        limit = st.slider("Results", min_value=5, max_value=30, value=10)
        st.divider()
        clear_clicked = st.button("Clear results", use_container_width=True)
        st.caption("Source: OpenWeb Ninja JSearch · India")

    if clear_clicked:
        st.session_state.jobs = []
        st.session_state.last_search = None
        st.session_state.search_error = None
        st.session_state.search_mode = None
        st.rerun()

    render_html(
        f'<div class="cf-top"><div class="cf-crumb">Workspace &nbsp; / &nbsp; '
        f'<strong>{html.escape(page)}</strong></div><div class="cf-account"><span '
        f'class="cf-avatar">CF</span> Job discovery</div></div>'
    )
    title = "Job Discovery Dashboard" if page == "Dashboard" else "Job listings"
    render_html(
        f'<div class="cf-title">{title}</div><p class="cf-subtitle">Search recent openings, '
        "review matching roles and visit the original job listing.</p>"
    )

    with st.container(border=True):
        with st.form("job_search_form", clear_on_submit=False):
            search_col, button_col = st.columns([4, 1.15], vertical_alignment="bottom")
            with search_col:
                role = st.text_input(
                    "Role, skills or keywords",
                    value="Data Analyst",
                    placeholder="e.g. Python Developer",
                    max_chars=80,
                )
            with button_col:
                submitted = st.form_submit_button(
                    "Search jobs", use_container_width=True, type="primary"
                )

    if submitted:
        st.session_state.jobs = []
        st.session_state.last_search = None
        st.session_state.search_error = None
        st.session_state.search_mode = None
        errors = validate(role, location, limit)
        if errors:
            st.session_state.search_error = " ".join(errors)
        else:
            try:
                configure_credentials()
                with st.spinner("Searching live job openings..."):
                    payload, mode = run_agent_search(
                        role.strip(), location.strip(), DATE_OPTIONS[date_label], remote_only, limit
                    )
                st.session_state.jobs = [
                    job for job in payload.get("data", []) if isinstance(job, dict)
                ][:limit]
                st.session_state.last_search = {
                    "role": role.strip(),
                    "location": location.strip(),
                    "date": date_label,
                    "remote": remote_only,
                }
                st.session_state.search_mode = mode
            except (AppConfigurationError, JobSearchError) as exc:
                st.session_state.search_error = str(exc)
            except Exception as exc:
                st.session_state.search_error = (
                    f"Search failed: {type(exc).__name__}. Check the API configuration."
                )

    if st.session_state.search_error:
        st.error(st.session_state.search_error)

    jobs = st.session_state.jobs
    search = st.session_state.last_search
    if page == "Dashboard":
        metric_col, chart_col = st.columns([1.05, 1], gap="medium")
        with metric_col:
            first_row = st.columns(2)
            second_row = st.columns(2)
            companies = {
                job.get("company")
                for job in jobs
                if job.get("company") and job.get("company") != "Company not specified"
            }
            locations = {
                job.get("location")
                for job in jobs
                if job.get("location") and job.get("location") != "Location not specified"
            }

            def metric_value(number: int) -> str:
                return str(number) if search else "—"

            with first_row[0]:
                render_metric("Matching roles", metric_value(len(jobs)), "indigo", "▤")
            with first_row[1]:
                render_metric("Companies", metric_value(len(companies)), "purple", "▦")
            with second_row[0]:
                render_metric(
                    "Remote roles",
                    metric_value(sum(bool(job.get("remote")) for job in jobs)),
                    "red",
                    "⌂",
                )
            with second_row[1]:
                render_metric("Locations", metric_value(len(locations)), "gold", "◎")
        with chart_col:
            render_breakdown(jobs, bool(search))

    if search:
        overview = generate_overview(jobs, search["role"], search["location"])
        scope = f"{search['date']} · {'Remote only' if search['remote'] else 'All work modes'}"
        mode = html.escape(st.session_state.search_mode or "Direct API")
        render_html(
            f'<div class="cf-summary"><strong>{html.escape(scope)}</strong> · {mode}<br>'
            f"{html.escape(overview)}</div>"
        )

    count_text = f"{len(jobs)} returned" if search else "Awaiting search"
    render_html(
        f'<div class="cf-list-header"><strong>Latest opportunities</strong>'
        f"<span>{count_text}</span></div>"
    )
    if jobs:
        for index in range(0, len(jobs), 2):
            columns = st.columns(2)
            for column, job in zip(columns, jobs[index : index + 2]):
                with column:
                    render_job_card(job)
    elif search:
        render_html(
            '<div class="empty-state"><strong>No matching jobs were returned.</strong><br>'
            "Try a broader location, a wider date range, or disable remote-only filtering.</div>"
        )
    else:
        render_html(
            '<div class="empty-state"><strong>Your job matches will appear here.</strong><br>'
            "Enter a role, adjust the filters and select Search jobs.</div>"
        )
    render_html(
        '<div class="footer">ConsoleFlare Jobs · Live listings may change or expire on the '
        "publisher website.</div>"
    )


if __name__ == "__main__":
    main()
