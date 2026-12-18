FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install uv for fast, deterministic dependency installation
RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

# Install core package; pass --build-arg INSTALL_LIVEKIT=true for LiveKit worker deployment
ARG INSTALL_LIVEKIT=false
RUN if [ "$INSTALL_LIVEKIT" = "true" ]; then \
        uv pip install --system --no-cache ".[livekit]"; \
    else \
        uv pip install --system --no-cache "."; \
    fi

# Non-root runtime user
RUN useradd --create-home --shell /bin/bash agentuser
USER agentuser

# Default command validates configuration and launches the LiveKit voice worker
CMD ["voice-agent", "worker"]
