# 03 · ReAct agents

`raw_react_agent.py` demonstrates a ReAct loop built from a text prompt, a scratchpad, manual action parsing, and ordinary Python tools. This is intentionally separate from the native function-calling example in `learning/02-tool-calling/`.

Run `uv run python learning/03-react-agents/raw_react_agent.py`. It uses `NVIDIA_API_KEY`. The module's `data/catalog.csv` is preserved from the original folder and has values that differ from the tool-calling catalog; see the CSV before comparing example answers.
