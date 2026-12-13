FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

WORKDIR /app
RUN pip install --no-cache-dir clickhouse-connect==0.8.18 confluent-kafka==2.8.2 pymongo==4.11.3
COPY app ./ingest/app
COPY etl.py ./ingest/etl.py

RUN useradd --create-home --uid 10001 ingest
USER ingest

CMD ["python", "-m", "ingest.etl"]
