"""FastAPI app of the AI server. Run: uvicorn app.main:app --port 8000"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app import config
from app.models import load_models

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
