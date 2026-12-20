# Job search agent

The primary job-search project provides a Streamlit dashboard and a command-line entrypoint over the same JSearch API integration. Search results and cards come from provider data. When `GROQ_API_KEY` is configured, a LangChain agent calls the search tool; when it is absent or the model path fails, the project searches JSearch directly.

## Setup

Set `JSEARCH_API_KEY` in the repository-root `.env` file. `GROQ_API_KEY` is optional. See the root [README](../../README.md) for `uv` setup.

## Run

```bash
uv run streamlit run projects/job-search-agent/app.py
uv run python projects/job-search-agent/cli.py --role "Data Analyst" --location "Bengaluru"
```

The app searches India listings. The CLI accepts `--role`, `--location`, `--date-posted`, `--remote-only`, and `--limit`. API responses are normalized and deduplicated across cursor pages. HTTP retries use bounded exponential backoff. Search results stay in Streamlit session state after submission; the primary path does not cache provider responses, so submitting the same search again can refresh listings.
