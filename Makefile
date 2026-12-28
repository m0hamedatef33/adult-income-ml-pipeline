.PHONY: install train test lint api docker-build docker-run

install:
	pip install -r requirements-dev.txt setuptools
	pip install -e . --no-build-isolation --no-deps

train:
	PYTHONPATH=src python -m adult_income.train --output-dir .

test:
	PYTHONPATH=src pytest -v

lint:
	ruff check src tests

api:
	PYTHONPATH=src uvicorn adult_income.api:app --reload --port 8000

docker-build:
	docker build -t adult-income-ml-api .

docker-run:
	docker run --rm -p 8000:8000 -v $(PWD)/models:/app/models adult-income-ml-api
