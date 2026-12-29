FROM ghcr.io/astral-sh/uv:0.13.9 AS uv

FROM python:3.12-slim

WORKDIR /app

COPY --from=uv /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

# Install locked production dependencies only.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application files.
COPY app.py api.py start.sh ./

# Copy only the original trained model.
COPY models/netguard_intrusion_classifier.joblib ./models/

# Create application log directory.
RUN mkdir -p /app/logs \
    && chmod +x /app/start.sh

EXPOSE 7860

CMD ["./start.sh"]
