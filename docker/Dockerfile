# syntax=docker/dockerfile:1

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies into an isolated venv for a smaller runtime image.
COPY docker/requirements.txt /app/requirements.txt
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN python -m pip install --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -r /app/requirements.txt

# Install the package (non-editable is preferred for containers).
COPY pyproject.toml README.md openenv.yaml /app/
COPY causal_graph_sandbox/ /app/causal_graph_sandbox/
RUN pip install --no-cache-dir .


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/opt/venv/bin:$PATH" \
    OPENENV_PORT=8000 \
    OPENENV_HOST=0.0.0.0 \
    MAX_CONCURRENT_ENVS=1 \
    ENABLE_WEB_INTERFACE=true

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/openenv.yaml /app/openenv.yaml

RUN groupadd --system app && useradd --system --gid app --home-dir /app --shell /usr/sbin/nologin app
USER app

EXPOSE 8000

CMD ["server"]
