"""Load the 2 ONNX models and the class labels ONCE, when the server starts."""
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import onnxruntime as ort

from app import config

log = logging.getLogger("tuoicay-ai")


@dataclass
class Models:
    detector: ort.InferenceSession
    classifier: ort.InferenceSession
    class_codes: list[str]  # index i of the classifier output = class_codes[i]
    mean: list[float]
    std: list[float]
    img_size: int


def _session(path: Path) -> ort.InferenceSession:
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ins = [(i.name, i.shape) for i in session.get_inputs()]
    outs = [(o.name, o.shape) for o in session.get_outputs()]
    log.info("Loaded %s  inputs=%s  outputs=%s", path.name, ins, outs)
    return session


def _labels_path() -> Path:
    for name in config.LABELS_FILES:
        path = config.MODELS_DIR / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"No labels file {config.LABELS_FILES} in {config.MODELS_DIR}")


def load_models() -> Models:
    detector = _session(config.MODELS_DIR / config.DETECTOR_FILE)
    classifier = _session(config.MODELS_DIR / config.CLASSIFIER_FILE)

    labels_path = _labels_path()
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    # Class order comes from the "index" field, never hard-coded.
    labels = sorted(data["labels"], key=lambda item: item["index"])
    class_codes = [item["id"] for item in labels]

    n_out = classifier.get_outputs()[0].shape[-1]
    if isinstance(n_out, int) and n_out != len(class_codes):
        raise ValueError(f"Classifier has {n_out} outputs but {labels_path.name} has {len(class_codes)} labels")

    log.info("Loaded %s: %d classes, modelVersion=%s", labels_path.name, len(class_codes), config.MODEL_VERSION)
    return Models(
        detector=detector,
        classifier=classifier,
        class_codes=class_codes,
        mean=data.get("mean", [0.485, 0.456, 0.406]),
        std=data.get("std", [0.229, 0.224, 0.225]),
        img_size=int(data.get("img_size", 224)),
    )
