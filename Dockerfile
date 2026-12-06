# Pinned interpreter and uv; dependencies come only from uv.lock (--frozen fails on any drift).
FROM python:3.12.13-slim-bookworm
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
ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "-m", "bondpricer", "all"]
