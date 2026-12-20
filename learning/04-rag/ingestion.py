from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MODULE_ROOT = Path(__file__).resolve().parent
SAMPLE_DOCUMENT_PATH = MODULE_ROOT / "data" / "sample-rag-document.md"
EMBEDDING_MODEL = "nvidia/nemotron-3-embed-1b"
DEFAULT_NAMESPACE = "agentic-ai-learning-demo"
load_dotenv(REPOSITORY_ROOT / ".env")


def load_source_document(path: str | Path = SAMPLE_DOCUMENT_PATH) -> Document:
    """Read one UTF-8 text file and attach a portable source label."""
    source_path = Path(path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"RAG source document does not exist: {source_path}")
    try:
        source = source_path.relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError:
        source = source_path.name
    return Document(
        page_content=source_path.read_text(encoding="utf-8"),
        metadata={"source": source},
    )


def split_documents(documents: list[Document]) -> list[Document]:
    """Split documents into overlapping chunks while preserving source metadata."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=120)
    return splitter.split_documents(documents)


def stable_document_id(document: Document) -> str:
    """Create a repeatable Pinecone ID from source path and chunk content."""
    source = str(document.metadata.get("source", "unknown-source")).replace("\\", "/")
    content = " ".join(document.page_content.split())
    identity = f"{source}\0{content}".encode("utf-8")
    return hashlib.sha256(identity).hexdigest()


def required_settings() -> tuple[str, str, str]:
    missing = [
        name
        for name in ("NVIDIA_API_KEY", "PINECONE_API_KEY", "PINECONE_INDEX_NAME")
        if not os.getenv(name)
    ]
    if missing:
        raise RuntimeError("Missing environment variables: " + ", ".join(missing))
    return (
        os.environ["NVIDIA_API_KEY"],
        os.environ["PINECONE_API_KEY"],
        os.environ["PINECONE_INDEX_NAME"],
    )


def ingest(path: str | Path = SAMPLE_DOCUMENT_PATH) -> int:
    _, pinecone_api_key, index_name = required_settings()
    documents = split_documents([load_source_document(path)])
    if not documents:
        raise ValueError("The RAG source document did not produce any text chunks.")

    namespace = os.getenv("PINECONE_NAMESPACE", DEFAULT_NAMESPACE)
    embeddings = NVIDIAEmbeddings(model=EMBEDDING_MODEL)
    vector_store = PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings,
        namespace=namespace,
        pinecone_api_key=pinecone_api_key,
    )
    ids = [stable_document_id(document) for document in documents]
    # Pinecone upserts these stable IDs. Re-running the same source replaces the
    # same vectors instead of adding another copy. This intentionally never clears an index.
    vector_store.add_documents(documents, ids=ids)
    return len(documents)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest one text file into a Pinecone namespace.")
    parser.add_argument(
        "--source",
        type=Path,
        default=SAMPLE_DOCUMENT_PATH,
        help="UTF-8 text file to split and ingest",
    )
    args = parser.parse_args()
    count = ingest(args.source)
    namespace = os.getenv("PINECONE_NAMESPACE", DEFAULT_NAMESPACE)
    print(f"Upserted {count} stable chunk(s) into namespace {namespace!r}.")


if __name__ == "__main__":
    main()
