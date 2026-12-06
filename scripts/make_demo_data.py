"""Génère data/demo_dataset.csv (données FICTIVES, pour tester sans le vrai dataset)."""
from think404.core.data import data_dir
from think404.demo import make_demo

if __name__ == "__main__":
    print("OK ->", make_demo(str(data_dir() / "demo_dataset.csv")))
