from __future__ import annotations

from ingestion import load_source_document, stable_document_id
from langchain_core.documents import Document
from retrieval import format_context_with_sources


def test_stable_rag_ids_repeat_and_change_with_source_or_content() -> None:
    first = Document(page_content="same passage", metadata={"source": "data/sample.md"})
    same = Document(page_content="same   passage", metadata={"source": "data/sample.md"})
    changed_source = Document(page_content="same passage", metadata={"source": "other.md"})
    changed_text = Document(page_content="different passage", metadata={"source": "data/sample.md"})

    assert stable_document_id(first) == stable_document_id(same)
    assert stable_document_id(first) != stable_document_id(changed_source)
    assert stable_document_id(first) != stable_document_id(changed_text)


def test_rag_context_includes_source_labels() -> None:
    documents = [
        Document(page_content="First fact.", metadata={"source": "a.md"}),
        Document(page_content="Second fact.", metadata={"source": "b.md"}),
    ]

    context = format_context_with_sources(documents)

    assert "[S1] a.md" in context
    assert "[S2] b.md" in context
    assert "First fact." in context
    assert "Second fact." in context


def test_sample_document_path_is_independent_of_working_directory(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)

    document = load_source_document()

    assert "synthetic sample" in document.page_content.lower()
    assert document.metadata["source"].endswith("learning/04-rag/data/sample-rag-document.md")
