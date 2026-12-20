# Synthetic sample document: ConsoleFlare job search

This document was created for the Agentic AI Learning RAG lesson. It is synthetic sample content, not the missing `consoleflareblog.txt` file mentioned by the earlier ingestion script.

## Search workflow

The ConsoleFlare learning project queries a job listings provider with a role, location, posting-date filter, and optional remote-only preference. The provider returns job records. The application normalizes those records before showing job titles, companies, locations, application links, and posting details.

## Retrieval lesson

Retrieval-augmented generation first divides source text into smaller chunks, embeds each chunk, and stores the vectors. A question is embedded and compared with stored vectors. The most relevant chunks are then supplied to a language model as context. A useful answer should separate supported facts from missing information and identify which source chunks support its claims.

## Limitations

Vector similarity is a retrieval signal, not a guarantee that a passage is complete or correct. The model can still make unsupported claims. Source labels help a reader check answers against the retrieved text.
