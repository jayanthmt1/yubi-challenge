# One command for reviewers: `make run` (Docker). Local equivalents need only uv.
IMAGE := yubi-p2
SEED  ?= 42
DATA  ?= data/sample
PY    := uv run --frozen python -m illiquid

run: build      ## build + tests + full backtest + price the sample bonds, inside Docker
	docker run --rm -v "$(CURDIR)/reports:/app/reports" $(IMAGE) sh -c "$(PY) run --seed $(SEED) && $(PY) value --data data/sample"

real: build     ## backtest on real US corporate bond trades, six separate years (about a minute)
	docker run --rm -v "$(CURDIR)/reports:/app/reports" $(IMAGE) $(PY) real

value: build    ## price your own bonds: make value DATA=/path/to/folder
	docker run --rm -v "$(abspath $(DATA)):/data:ro" -v "$(CURDIR)/reports:/app/reports" $(IMAGE) $(PY) value --data /data

build:          ## the build fails if any test fails
	docker build -t $(IMAGE) .

test: build
	docker run --rm $(IMAGE) uv run --frozen pytest -q

local-run:
	PYTHONPATH=src $(PY) run --seed $(SEED)

local-real:
	PYTHONPATH=src $(PY) real

local-value:
	PYTHONPATH=src $(PY) value --data "$(DATA)"

local-test:
	uv run --frozen pytest -q

.PHONY: run real value build test local-run local-real local-value local-test
