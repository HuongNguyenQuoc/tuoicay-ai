"""All settings of the AI server. Every value can be changed with an environment variable."""
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Folder with the model files (gitignored). Default: tuoicay-ai/models
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT_DIR / "models"))

DETECTOR_FILE = os.getenv("DETECTOR_FILE", "leaf_detector.onnx")
CLASSIFIER_FILE = os.getenv("CLASSIFIER_FILE", "leaf_disease_model.onnx")
# First file that exists wins. Android export = leaf_labels.json, Colab export_onnx.py = labels.json
LABELS_FILES = [f for f in [os.getenv("LABELS_FILE"), "leaf_labels.json", "labels.json"] if f]

# Sent to tuoicay-api in every answer. The API column is VARCHAR(20).
MODEL_VERSION = os.getenv("MODEL_VERSION", "v0-10cls-tomato")
if len(MODEL_VERSION) > 20:
    raise ValueError(f"MODEL_VERSION must be <= 20 chars, got {len(MODEL_VERSION)}: {MODEL_VERSION!r}")

# Pipeline constants (same values as the old ai/config.py and the Android app)
DET_CONF = float(os.getenv("DET_CONF", "0.25"))      # detector score >= this
DET_SIZE = 640                                         # detector input size
LEAF_MIN_SIDE = int(os.getenv("LEAF_MIN_SIDE", "32"))  # drop leaves whose short side < this (px)
MAX_LEAVES = int(os.getenv("MAX_LEAVES", "12"))        # score at most this many leaves
