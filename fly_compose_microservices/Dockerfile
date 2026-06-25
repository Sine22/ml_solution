FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY api_service/requirements.txt .
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

COPY api_service ./api_service

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api_service.main:app --host 0.0.0.0 --port ${APP_PORT:-8000}"]

