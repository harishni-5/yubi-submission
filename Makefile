# TrueMark - one-command entry points
#   make run        build + backtest + serve dashboard (Docker if available, else local venv)
#   make evaluate   build + full test-suite + backtest report, then exit (CI / graders)
PORT ?= 8000
SEED ?= 7
DATA ?=
IMAGE := truemark:1.0.0
PY := .venv/bin/python
RUN_ARGS := $(if $(DATA),--data $(DATA),--seed $(SEED))

.PHONY: run docker-run local venv test evaluate bench sample-data clean

run:
	@if command -v docker >/dev/null 2>&1; then $(MAKE) docker-run; else $(MAKE) local; fi

docker-run:
	docker build -t $(IMAGE) .
	docker run --rm -p $(PORT):8000 $(if $(wildcard .env),--env-file .env,) -e GROQ_API_KEY -e GEMINI_API_KEY -e OPENROUTER_API_KEY $(IMAGE) \
		python -m truemark run --port 8000 $(RUN_ARGS)

venv: .venv/.ok
.venv/.ok: requirements.lock
	python3 -m venv .venv
	$(PY) -m pip install -q --no-deps -r requirements.lock
	$(PY) -m pip check
	touch .venv/.ok

local: venv
	PYTHONPATH=src PYTHONHASHSEED=0 $(PY) -m truemark run --port $(PORT) $(RUN_ARGS)

test: venv
	PYTHONPATH=src $(PY) -m pytest -q tests

evaluate: venv
	PYTHONPATH=src $(PY) -m pytest -q tests
	PYTHONPATH=src PYTHONHASHSEED=0 $(PY) -m truemark run --no-serve $(RUN_ARGS)

bench: venv
	PYTHONPATH=src $(PY) -m truemark bench --seeds 3

sample-data: venv
	PYTHONPATH=src $(PY) -m truemark export --out data/sample --seed $(SEED)

clean:
	rm -rf .venv reports .pytest_cache .hypothesis
