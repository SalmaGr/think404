"""Nettoie master_environmental_dataset.csv et écrit data/clean_dataset.parquet (fichier léger pour GitHub)."""
import sys

from think404.core.data import _read_csv, clean, data_dir

if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else str(data_dir() / "master_environmental_dataset.csv")
    df = clean(_read_csv(src))
    out = data_dir() / "clean_dataset.parquet"
    df.to_parquet(out, index=False)
    print(f"OK -> {out} ({df.shape[0]} lignes, {df.shape[1]} colonnes, {df['Model'].nunique()} modèles)")
