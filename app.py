import sys
import runpy
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent / "projects" / "job-search-agent"

sys.path.insert(0, str(APP_DIR))

runpy.run_path(str(APP_DIR / "app.py"), run_name="__main__")
