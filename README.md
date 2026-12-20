# Agentic AI Learning

A practical, beginner-friendly collection of small Python examples for learning agentic AI. Each module focuses on one idea, while `projects/` contains complete applications and `experiments/` holds variants that are useful to compare.

## Learning roadmap

| Module | Status | What you will learn |
| --- | --- | --- |
| [01 · LangChain](learning/01-langchain/README.md) | Implemented | Prompt templates and document summarization |
| [02 · Tool calling](learning/02-tool-calling/README.md) | Implemented | Structured tools, tool results, and a shopping assistant |
| [03 · ReAct agents](learning/03-react-agents/README.md) | Implemented | A manually prompted ReAct loop and its parsing trade-offs |
| [04 · RAG](learning/04-rag/README.md) | Implemented, external services required | Text splitting, Pinecone ingestion, retrieval, and source labels |

## Projects

- [Job search agent](projects/job-search-agent/README.md) — Streamlit job search UI plus a command-line entrypoint. JSearch is required; Groq is optional and enables the tool-calling path.
- [NVIDIA job search experiment](experiments/job-search-nvidia/README.md) — alternate Streamlit dashboard using NVIDIA when configured, with a direct API fallback.

## Technologies

Implemented examples use Python, LangChain, LangChain tools, Groq, NVIDIA AI Endpoints, Streamlit, and Pinecone. LangGraph and MCP are future learning topics; this repository does not yet contain a LangGraph workflow or MCP client/server.

## Repository structure

```text
learning/                 Focused lessons, grouped by topic
projects/                 Complete applications
experiments/              Alternative implementations and prototypes
docs/presentations/       Existing RAG slide decks
tests/                    Offline unit tests with mocked network calls
.streamlit/config.toml    Shared Streamlit theme and server settings
```

See [AGENTS.md](AGENTS.md) for naming, documentation, and quality rules.

## Setup

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
```

On PowerShell, use `Copy-Item .env.example .env`. Add only the keys needed for the project you plan to run. The `.env` file is ignored by Git.

For PyCharm, open the repository and select the `uv`-created interpreter at `.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on macOS/Linux. In GitHub Codespaces, the devcontainer installs the locked environment and opens the primary Streamlit app on port 8501.

## Run examples

```bash
# Primary job search app
uv run streamlit run projects/job-search-agent/app.py

# Job search CLI
uv run python projects/job-search-agent/cli.py --role "Data Analyst" --location "Bengaluru"

# Alternate NVIDIA dashboard
uv run streamlit run experiments/job-search-nvidia/app.py

# Learning examples
uv run python learning/01-langchain/prompt_template.py
uv run python learning/01-langchain/document_summarization.py
uv run python learning/02-tool-calling/shopping_agent.py
uv run python learning/03-react-agents/raw_react_agent.py
uv run python learning/04-rag/check_index.py
uv run python learning/04-rag/ingestion.py
uv run python learning/04-rag/retrieval.py
```

The RAG commands require an existing Pinecone index whose dimension matches the configured NVIDIA embedding model. The examples upsert into the configured namespace and do not create or clear an index.

## Environment variables

| Variable | Required for | Notes |
| --- | --- | --- |
| `JSEARCH_API_KEY` | Both job search apps and CLI | Live job listing API key |
| `GROQ_API_KEY` | Primary app/CLI agent path | Optional; without it, searches use JSearch directly |
| `NVIDIA_API_KEY` | NVIDIA dashboard and model examples | Optional for the dashboard; required for NVIDIA model calls |
| `NVIDIA_MODEL` | NVIDIA dashboard | Optional model override |
| `PINECONE_API_KEY` | RAG examples | Pinecone account key |
| `PINECONE_INDEX_NAME` | RAG examples | Existing index name |
| `PINECONE_NAMESPACE` | RAG examples | Optional; defaults to `agentic-ai-learning-demo` |

## Quality checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Tests mock external HTTP calls and do not invoke paid model APIs or Pinecone.

## Future roadmap

- Add a small LangGraph state-machine example with an offline test.
- Add an MCP client/server lesson with a local mock tool.
- Expand RAG evaluation and citation tests without requiring hosted services in CI.
