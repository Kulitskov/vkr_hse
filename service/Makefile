.PHONY: install run test fmt sample-xlsx

install:
	pip install -r requirements.txt

run:
	uvicorn app.main:app --reload --port 8000

test:
	pytest -q

sample-xlsx:
	python examples/make_xlsx.py
