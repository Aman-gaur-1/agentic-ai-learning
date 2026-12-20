# 04 · Retrieval-augmented generation

This module contains a minimal text ingestion and retrieval example backed by Pinecone and NVIDIA embeddings. `data/sample-rag-document.md` is a newly created synthetic teaching document because the original `consoleflareblog.txt` referenced by the old script was not present in the repository. It is not a recovered copy.

Set `NVIDIA_API_KEY`, `PINECONE_API_KEY`, and `PINECONE_INDEX_NAME`. The index must already exist and use the configured embedding dimension. `PINECONE_NAMESPACE` is optional and defaults to `agentic-ai-learning-demo`.

Run `check_index.py` first, then `ingestion.py` and `retrieval.py`. Ingestion uses deterministic IDs and upserts into the selected namespace. It never clears an index. If the source changes and old chunks should be removed, use a new namespace or perform an explicitly reviewed cleanup outside this example.
