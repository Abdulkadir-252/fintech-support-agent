FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt "psycopg[binary]>=3.2"

COPY app ./app

# Run as a non-root user. The default SQLite database lives in /app/data, which that user owns;
# set DATABASE_URL to PostgreSQL (see docker-compose.yml) for real deployments.
RUN useradd --create-home appuser && mkdir /app/data && chown appuser /app/data
ENV DATABASE_URL=sqlite:////app/data/support_agent.db
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
