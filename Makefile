IMAGE ?= bondpricer

.PHONY: run test bench local-run docker-test gen

# Single command: build the pinned image and run the full pipeline on sample data.
run:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

docker-test:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) pytest

# Same pipeline without Docker (needs uv).
local-run:
	uv sync --frozen
	PYTHONPATH=src uv run --no-editable python -m bondpricer all

test:
	uv sync --frozen
	uv run pytest

bench:
	PYTHONPATH=src uv run python -m bondpricer bench

gen:
	PYTHONPATH=src uv run python -m bondpricer gen --seed $(SEED) --out $(OUT)
