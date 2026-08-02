.PHONY: install lint type test parameters smoke

install:
	pip install -e ".[dev]"

lint:
	ruff check .

type:
	mypy src

test:
	pytest -q

parameters:
	python scripts/count_parameters.py

smoke:
	python scripts/run_smoke.py --model hybrid --steps 5 --device cpu --dtype float32 --output artifacts/cpu/hybrid
	python scripts/run_smoke.py --model transformer --steps 5 --device cpu --dtype float32 --output artifacts/cpu/transformer
