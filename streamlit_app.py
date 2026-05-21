"""Streamlit Community Cloud entry point (default main file)."""
import sys
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"

for path in (str(ROOT), str(FRONTEND)):
    if path not in sys.path:
        sys.path.insert(0, path)

runpy.run_path(str(FRONTEND / "app.py"), run_name="__main__")
