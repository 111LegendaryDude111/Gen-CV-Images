.PHONY: install run clean

install:
	pip install poetry
	poetry install

run:
	poetry run streamlit run app.py

clean:
	rm -rf .venv
	find . -type d -name "__pycache__" -exec rm -rf {} +
