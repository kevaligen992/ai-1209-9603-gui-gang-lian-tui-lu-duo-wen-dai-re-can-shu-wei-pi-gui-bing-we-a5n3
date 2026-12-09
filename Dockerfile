FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY config ./config
COPY src ./src
COPY tests ./tests
COPY docs ./docs
COPY README.md ./

EXPOSE 8000

CMD ["python3", "-m", "anneal_zone_batch.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
