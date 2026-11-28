# Real or AI? - one image, two services. Runs on any Docker host
# (Oracle Cloud Always Free ARM VM, a VPS, Render/Railway paid plans, HF Spaces).
#
#   docker build -t real-or-ai .
#   Web app (default):  docker run -p 8501:8501 real-or-ai
#   REST API:           docker run -p 8000:8000 real-or-ai \
#                           uvicorn app.api:app --host 0.0.0.0 --port 8000
#
# The trained checkpoints are NOT baked into the image. On first start they are
# downloaded from the Hugging Face model repo ($MODEL_REPO) at the pinned commit
# and checked against their SHA-256 (src/config.py). Mount a volume on
# /app/models to keep them between restarts:  -v realorai-models:/app/models
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/models MODEL_REPO=rayyanch/real-or-ai-models \
    PORT=8501 MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=2 \
    HF_HOME=/app/.cache/huggingface
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-deploy.txt .
# CPU-only PyTorch (x86_64 and arm64 wheels exist on this index)
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-deploy.txt

COPY src/ src/
COPY app/ app/
COPY .streamlit/ .streamlit/

RUN useradd -m appuser && mkdir -p /app/models /app/.cache && chown -R appuser /app
USER appuser

EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
    CMD curl -fs "http://localhost:${PORT}/_stcore/health" || curl -fs "http://localhost:${PORT}/health" || exit 1
CMD ["sh", "-c", "streamlit run app/streamlit_app.py --server.port ${PORT} --server.address 0.0.0.0 --server.headless true"]
