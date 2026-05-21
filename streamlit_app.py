"""Streamlit Community Cloud entry point (default main file)."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "frontend" / "app.py"), run_name="__main__")
