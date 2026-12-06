"""Fixtures partagées : un jeu de données FICTIF généré dans un dossier temporaire."""
import shutil
from pathlib import Path

import pytest

from think404.core import data as D
from think404.demo import make_demo

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def demo_data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    make_demo(str(d / "demo_dataset.csv"), start="2026-11-01", end="2026-11-18")
    shutil.copy(ROOT / "data" / "faq_cache.json", d / "faq_cache.json")
    mp = pytest.MonkeyPatch()
    mp.setenv("THINK404_DATA_DIR", str(d))
    mp.delenv("GEMINI_API_KEY", raising=False)   # tests toujours hors ligne
    mp.delenv("GOOGLE_API_KEY", raising=False)
    D.load.cache_clear()
    yield d
    mp.undo()


@pytest.fixture(scope="session")
def df(demo_data_dir):
    return D.load()


@pytest.fixture(autouse=True)
def fresh_memory(demo_data_dir):
    """Chaque test démarre sans cache de réponses ni journal."""
    from think404.agent import memory
    memory.clear_cache()
    log = demo_data_dir / "logs" / "requests.jsonl"
    if log.exists():
        log.unlink()
    yield
