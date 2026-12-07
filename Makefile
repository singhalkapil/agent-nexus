.PHONY: demo test lint

demo:
	python demo_offline.py

test:
	pytest -v

lint:
	ruff check src tests
