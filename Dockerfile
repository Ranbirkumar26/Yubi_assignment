# Stage 1 builds the Rust kernel wheel; the runtime ships only Python deps plus that wheel,
# so the image carries no compiler. Every base is pinned; deps come from uv.lock.
FROM python:3.12.13-slim-bookworm AS kernel
COPY --from=rust:1.95.0-slim-bookworm /usr/local/cargo /usr/local/cargo
COPY --from=rust:1.95.0-slim-bookworm /usr/local/rustup /usr/local/rustup
COPY --from=ghcr.io/astral-sh/uv:0.11.4 /uv /usr/local/bin/uv
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH \
    UV_LINK_MODE=copy
# Linker only; the rust image's toolchain needs cc.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY kernel ./kernel
# maturin is pinned in kernel/pyproject.toml's build-system; uv resolves it for the build.
RUN uv build --wheel --out-dir /wheels kernel

# Stage 2 builds the static dashboard; only dist/ reaches the runtime image.
FROM node:22.23.1-slim AS dashboard
RUN npm install -g pnpm@11.17.0
WORKDIR /dash
COPY dashboard/package.json dashboard/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY dashboard ./
RUN pnpm build

FROM python:3.12.13-slim-bookworm
# Links the GHCR package to this repo so it inherits the repo's public visibility.
LABEL org.opencontainers.image.source="https://github.com/Ranbirkumar26/Yubi_assignment"
COPY --from=ghcr.io/astral-sh/uv:0.11.4 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1
WORKDIR /app
# Dependency layer first so source edits do not invalidate the install cache.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project
COPY src ./src
COPY data ./data
COPY tests ./tests
RUN uv sync --frozen
COPY --from=dashboard /dash/dist /app/static
ENV BONDPRICER_STATIC=/app/static
COPY --from=kernel /wheels /wheels
RUN uv pip install --no-deps /wheels/*.whl
ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "-m", "bondpricer", "all"]
