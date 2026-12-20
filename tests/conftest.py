from __future__ import annotations

import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REPOSITORY_ROOT / "projects" / "job-search-agent"
TOOL_LESSON_ROOT = REPOSITORY_ROOT / "learning" / "02-tool-calling"
RAG_LESSON_ROOT = REPOSITORY_ROOT / "learning" / "04-rag"
REACT_LESSON_ROOT = REPOSITORY_ROOT / "learning" / "03-react-agents"

for module_path in (PROJECT_ROOT, TOOL_LESSON_ROOT, RAG_LESSON_ROOT, REACT_LESSON_ROOT):
    sys.path.insert(0, str(module_path))
