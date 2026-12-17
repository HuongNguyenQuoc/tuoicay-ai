"""FastAPI app of the AI server. Run: uvicorn app.main:app --port 8000"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile

from app import config
from app.models import load_models
from app.pipeline import BadImageError, analyze

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # same limit as tuoicay-api (10 MB)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: the models stay in memory for every request.
    app.state.models = load_models()
    yield


app = FastAPI(title="tuoicay-ai", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    models = request.app.state.models
    return {
        "status": "ok",
        "modelVersion": config.MODEL_VERSION,
        "classes": len(models.class_codes),
        "detector": models.detector is not None,
        "classifier": models.classifier is not None,
    }


@app.post("/predict")
def predict(request: Request, image: UploadFile = File(...)) -> dict:
    # A normal "def" (not "async def"): FastAPI runs it in a worker thread,
    # so the slow ONNX work does not block other requests.
    data = image.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Empty image")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB")
    try:
        return analyze(request.app.state.models, data)
    except BadImageError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
