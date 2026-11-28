# One image, two services:
#   API (default):  docker run -p 8000:8000 -v $(pwd)/models:/app/models real-or-ai
#   Web app:        docker run -p 8501:8501 -v $(pwd)/models:/app/models real-or-ai \
#                       streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/app/models PORT=8000
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-deploy.txt

COPY src/ src/
COPY app/ app/
COPY models/ models/

RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT}"]
