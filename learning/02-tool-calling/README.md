# 02 · Tool calling

`shopping_agent.py` demonstrates native LangChain tool binding with two tools: catalog lookup and discount application. The agent loop executes every tool call returned by the model and feeds each tool result back with its call ID.

Run `uv run python learning/02-tool-calling/shopping_agent.py`. It uses `NVIDIA_API_KEY` for the model call. The root `catalog.csv` and `products.csv` were different datasets; both are preserved here with descriptive names. The agent uses `data/catalog.csv`. `data/products.csv` remains an unused inventory snapshot and is not treated as a replacement.
