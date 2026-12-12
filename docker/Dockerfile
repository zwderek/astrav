# syntax=docker/dockerfile:1.9
# docker/Dockerfile — Project ASTRA-V Two-Plane BuildKit Multi-Stage Blueprint

ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# ---------- Stage 1: Plane B (Air-Gapped Science Sandbox) Builder ----------
FROM base AS sandbox-builder
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /bin/
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra science
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --extra science

# Pre-bake offline Astropy config and Matplotlib fontlist seed (not directly in MPLCONFIGDIR)
RUN mkdir -p /opt/astrav/config/astropy /opt/astrav/seed/matplotlib && \
    printf "[utils.iers]\nauto_download = False\nauto_max_age = None\n\n[utils.data]\nallow_internet = False\n" \
      > /opt/astrav/config/astropy/astropy.cfg && \
    MPLCONFIGDIR=/opt/astrav/seed/matplotlib \
    ASTROPY_CONFIG_DIR=/opt/astrav/config/astropy \
    ASTROPY_CACHE_DIR=/tmp/astropy_build_cache \
    ASTROPY_ALLOW_INTERNET=False \
    /app/.venv/bin/python -c "import matplotlib; matplotlib.use('Agg'); import matplotlib.font_manager as fm; fm._load_fontmanager(try_read_cache=False)" && \
    rm -rf /tmp/astropy_build_cache && \
    chmod -R a+rX /app/.venv /opt/astrav

# ---------- Stage 2: Plane B Runtime (Zero Network/DB/UI/MCP/LLM Deps) ----------
FROM base AS sandbox-runtime
ARG UID=1000
ARG GID=1000
RUN if ! getent group "${GID}" >/dev/null 2>&1; then \
        groupadd -g "${GID}" astrav; \
    fi && \
    if ! getent passwd "${UID}" >/dev/null 2>&1; then \
        useradd -u "${UID}" -g "${GID}" -M -d /tmp -s /usr/sbin/nologin astrav; \
    fi

COPY --from=sandbox-builder /app/.venv /app/.venv
COPY --from=sandbox-builder /opt/astrav /opt/astrav
COPY docker/sandbox-entrypoint.sh /usr/local/bin/sandbox-entrypoint.sh
RUN chmod 0755 /usr/local/bin/sandbox-entrypoint.sh && \
    chmod -R a+rX /app/.venv /opt/astrav

ENV PATH="/app/.venv/bin:$PATH" \
    ASTROPY_CONFIG_DIR=/opt/astrav/config/astropy \
    ASTROPY_CACHE_DIR=/tmp/astropy_cache \
    ASTROPY_ALLOW_INTERNET=False \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/.cache \
    HOME=/tmp \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PYTHONHASHSEED=0

USER ${UID}:${GID}
ENTRYPOINT ["/usr/local/bin/sandbox-entrypoint.sh", "astrav-sandbox"]
CMD ["--help"]

# ---------- Stage 3: Plane A (Network-Edge Orchestrator + UI) Builder ----------
FROM base AS app-builder
ARG INSTALL_CLOUD=false
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /bin/
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    CLOUD_FLAG=""; \
    if [ "${INSTALL_CLOUD}" = "true" ]; then CLOUD_FLAG="--extra cloud"; fi; \
    uv sync --frozen --no-dev --no-install-project --extra local --extra agents --extra ui ${CLOUD_FLAG}
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    CLOUD_FLAG=""; \
    if [ "${INSTALL_CLOUD}" = "true" ]; then CLOUD_FLAG="--extra cloud"; fi; \
    uv sync --frozen --no-dev --no-editable --extra local --extra agents --extra ui ${CLOUD_FLAG}

# ---------- Stage 4: Plane A Runtime ----------
FROM base AS app-runtime
ARG UID=1000
ARG GID=1000
RUN mkdir -p /home/astrav && \
    if ! getent group "${GID}" >/dev/null 2>&1; then \
        groupadd -g "${GID}" astrav; \
    fi && \
    if ! getent passwd "${UID}" >/dev/null 2>&1; then \
        useradd -u "${UID}" -g "${GID}" -M -d /home/astrav -s /bin/sh astrav; \
    fi && \
    chown -R "${UID}:${GID}" /home/astrav && \
    chmod 0755 /home/astrav

COPY --from=app-builder /app/.venv /app/.venv
RUN chmod -R a+rX /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    HOME=/home/astrav \
    XDG_CACHE_HOME=/tmp/.cache \
    MPLCONFIGDIR=/tmp/mpl

USER ${UID}:${GID}
ENTRYPOINT ["astrav"]
CMD ["--help"]
