FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./ingest/app
COPY etl.py ./ingest/etl.py

RUN useradd --create-home --uid 10001 ingest
USER ingest

CMD ["python", "-m", "ingest.etl"]
