"""
REST API for the Real-or-AI detector (FastAPI).

Run locally:
    uvicorn app.api:app --host 0.0.0.0 --port 8000
    # interactive docs: http://localhost:8000/docs

Endpoints
    GET  /health                   service status + loaded models
    GET  /models                   details of every loaded checkpoint
    POST /predict                  multipart image upload -> label + probabilities
                                   query: model=<name>, explain=true (Grad-CAM PNG, base64)
    POST /predict/batch            several images at once
    POST /compare                  one image through every loaded model
    POST /robustness               AI-probability as the image is degraded

Model checkpoints are read from $MODEL_DIR (default: ./models/*.pt).
"""

import os
import sys
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.inference import Predictor, load_image  # noqa: E402

MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", 10))
ALLOWED = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff", "application/octet-stream"}
VERSION = "1.0.0"

app = FastAPI(title="Real or AI? - AI-generated image detector", version=VERSION,
              description="CS455 Deep Learning project. Upload an image; the model returns whether "
                          "it is a real photo or AI-generated, with probabilities and an optional "
                          "Grad-CAM heatmap.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_predictor: Predictor | None = None


def predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor(os.environ.get("MODEL_DIR", config.MODEL_DIR))
    return _predictor


async def _read(file: UploadFile) -> bytes:
    if file.content_type not in ALLOWED:
        raise HTTPException(415, f"Unsupported file type {file.content_type}. Send JPEG, PNG or WebP.")
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB:.0f} MB")
    if not data:
        raise HTTPException(400, "Empty file")
    try:
        load_image(data)
    except Exception:
        raise HTTPException(400, "Could not read the file as an image")
    return data


def _models_or_503():
    p = predictor()
    if not p.available:
        raise HTTPException(503, f"No trained model found in {p.model_dir}. Copy a best.pt file there.")
    return p


@app.get("/health")
def health():
    p = predictor()
    return {"status": "ok" if p.available else "no_model", "version": VERSION,
            "models": p.available, "default_model": p.default, "device": str(p.device)}


@app.get("/models")
def models():
    return predictor().meta


@app.post("/predict")
async def predict(file: UploadFile = File(...), model: str | None = Query(None),
                  explain: bool = Query(False), provenance: bool = Query(True)):
    p = _models_or_503()
    data = await _read(file)
    try:
        result = p.predict(data, model, explain=explain, provenance=provenance)
    except KeyError as e:
        raise HTTPException(404, str(e))
    result["filename"] = file.filename
    return result


@app.post("/predict/batch")
async def predict_batch(files: list[UploadFile] = File(...), model: str | None = Query(None)):
    p = _models_or_503()
    if len(files) > 32:
        raise HTTPException(413, "At most 32 images per request")
    out = []
    for f in files:
        try:
            r = p.predict(await _read(f), model, explain=False, provenance=False)
            r["filename"] = f.filename
        except HTTPException as e:
            r = {"filename": f.filename, "error": e.detail}
        out.append(r)
    return {"results": out}


@app.post("/compare")
async def compare(file: UploadFile = File(...)):
    p = _models_or_503()
    return {"filename": file.filename, "results": p.compare(await _read(file))}


@app.post("/robustness")
async def robustness(file: UploadFile = File(...), kind: str = Query("jpeg"), model: str | None = Query(None)):
    p = _models_or_503()
    if kind not in config.ROBUSTNESS_LEVELS:
        raise HTTPException(400, f"kind must be one of {list(config.ROBUSTNESS_LEVELS)}")
    img = load_image(await _read(file))
    return {"kind": kind, "results": p.robustness(img, kind, config.ROBUSTNESS_LEVELS[kind], model)}
