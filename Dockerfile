# Dockerfile — runs the RAG Assistant web app on Hugging Face Spaces (Docker SDK).
# HF Spaces serves whatever listens on port 7860.

FROM python:3.11-slim

# onnxruntime (used by fastembed for the embedder + reranker) needs libgomp1.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# HF Spaces runs the container as a non-root user (uid 1000). Create it so caches are writable.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/home/user/.cache/fastembed \
    HF_HOME=/home/user/.cache/huggingface

WORKDIR /home/user/app

# Install Python deps first so this layer caches between code changes.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Pre-download the two models at BUILD time → the first user request is fast, not a 2-min download.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-small-en-v1.5')" \
 && python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; TextCrossEncoder(model_name='Xenova/ms-marco-MiniLM-L-6-v2')"

# Copy the rest of the app (secrets and heavy folders are excluded via .dockerignore).
COPY --chown=user . .

EXPOSE 7860

# Production server: ONE worker (models load once, shared by all threads) and 2 threads. A streamed answer
# holds a thread ~5-12s, so 2 threads serve ~10+ answers/minute — more than the Groq free tier allows
# (measured: ~4-8 answers/minute), so extra threads would only add memory risk on a 512 MB host.
# WEB_THREADS can raise it if you upgrade the Groq tier. Shell form so ${PORT} / ${WEB_THREADS} expand.
CMD gunicorn --workers 1 --threads ${WEB_THREADS:-2} --timeout 180 --bind 0.0.0.0:${PORT:-7860} --pythonpath app,query server:app
