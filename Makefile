.PHONY: install lint typecheck test check demo
install:
	python -m pip install -e '.[dev]'
lint:
	ruff check src tests
	ruff format --check src tests
typecheck:
	mypy src
test:
	pytest
check: lint typecheck test
demo:
	evalr run --baseline
	evalr run --model demo:demo-bad
	evalr report
