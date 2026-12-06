IMAGE ?= bondpricer
REMOTE ?= ghcr.io/ranbirkumar26/yubi-bond:latest

.PHONY: serve run run-build test bench local-run docker-test gen kernel test-all

# Single command. Pulls the image CI built from this repo (fast on a cold machine); if the pull
# fails (offline, package private, no matching arch) it builds from source instead.
run:
	docker pull $(REMOTE) && docker tag $(REMOTE) $(IMAGE) || docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

# Always build from source (about 6 minutes cold: Rust toolchain and dashboard stages).
run-build:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

# API (and dashboard once built) on http://localhost:8000; docs at /docs.
serve:
	docker build -t $(IMAGE) .
	docker run --rm -p 8000:8000 $(IMAGE) python -m bondpricer serve --host 0.0.0.0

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

# Build the optional Rust kernel into the project environment (needs a Rust toolchain).
kernel:
	uv sync --frozen
	uv run maturin develop --release -m kernel/Cargo.toml

# Whole suite on both numeric backends.
test-all: kernel
	BONDPRICER_BACKEND=numpy uv run pytest
	BONDPRICER_BACKEND=rust uv run pytest

bench:
	PYTHONPATH=src uv run python -m bondpricer bench

gen:
	PYTHONPATH=src uv run python -m bondpricer gen --seed $(SEED) --out $(OUT)
