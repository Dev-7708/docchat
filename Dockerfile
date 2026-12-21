FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY docchat docchat
COPY sample_docs sample_docs

RUN useradd --create-home app && mkdir /data && chown app /data
USER app

# Download the two search models now, so the first question is fast and needs no internet for them.
RUN python -c "from docchat.ingest import get_collection; from docchat.rerank import best_first; \
get_collection(None).add(ids=['warm-up'], documents=['warm-up']); best_first('warm-up', ['warm-up'])"

# The index is stored in /data, so a mounted volume keeps it between runs.
ENV DOCCHAT_DB_DIR=/data/chroma
VOLUME /data

EXPOSE 8000
CMD ["python", "-m", "docchat", "serve", "--host", "0.0.0.0"]
