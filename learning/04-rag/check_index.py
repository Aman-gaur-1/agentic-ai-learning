from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from pinecone import Pinecone

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPOSITORY_ROOT / ".env")


def main() -> None:
    required = ("NVIDIA_API_KEY", "PINECONE_API_KEY", "PINECONE_INDEX_NAME")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError("Missing environment variables: " + ", ".join(missing))

    embeddings = NVIDIAEmbeddings(model="nvidia/nemotron-3-embed-1b")
    vector_dimension = len(embeddings.embed_query("RAG project setup verification"))
    client = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = client.describe_index(name=os.environ["PINECONE_INDEX_NAME"])
    index_dimension = index.dimension

    print(f"Embedding dimension: {vector_dimension}")
    print(f"Pinecone index dimension: {index_dimension}")
    if vector_dimension != index_dimension:
        raise RuntimeError(
            "The Pinecone index dimension does not match the embedding model. "
            "Use a compatible existing index; this script does not create or modify one."
        )


if __name__ == "__main__":
    main()
