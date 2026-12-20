# NVIDIA job search experiment

This is the alternate NVIDIA-based Streamlit dashboard preserved from the original `test.py`. Its file is now named `app.py` because it is an application, not a test suite. It can use NVIDIA for an AI overview and falls back to direct JSearch results if the model is unavailable.

Run it from the repository root with `uv run streamlit run experiments/job-search-nvidia/app.py`. It requires `JSEARCH_API_KEY`; `NVIDIA_API_KEY` is optional.
