.PHONY: install demo data test lint run eval

install:   ## Installer le package et les outils de dev
	pip install -e ".[dev]"
demo:      ## Générer des données FICTIVES pour tester
	python scripts/make_demo_data.py
data:      ## CSV officiel -> data/clean_dataset.parquet
	python scripts/prepare_data.py
test:      ## Lancer les tests
	pytest
lint:      ## Vérifier le style
	ruff check src tests scripts streamlit_app.py
run:       ## Lancer l'application
	streamlit run streamlit_app.py
eval:      ## Évaluation sur 30 questions -> reports/
	python -m think404.evaluation.run_eval
