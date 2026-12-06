"""Point d'entrée Streamlit (local et Streamlit Community Cloud) : streamlit run streamlit_app.py"""
import pathlib
import runpy
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
runpy.run_module("think404.app", run_name="__main__")
