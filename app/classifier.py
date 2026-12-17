"""Leaf disease classifier (EfficientNet-B0 ONNX). Same preprocessing as torchvision in the old ai/model.py:
Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize(ImageNet)."""
import numpy as np
from PIL import Image

from app.models import Models

RESIZE = 256


def _preprocess(crop: Image.Image, img_size: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    # Resize(256): short side -> 256, keep ratio (torchvision rounds the long side down with int())
    w, h = crop.size
    if w <= h:
        nw, nh = RESIZE, int(RESIZE * h / w)
    else:
        nw, nh = int(RESIZE * w / h), RESIZE
    crop = crop.resize((nw, nh), Image.BILINEAR)
    # CenterCrop(224), same rounding as torchvision
    left = int(round((nw - img_size) / 2.0))
    top = int(round((nh - img_size) / 2.0))
    crop = crop.crop((left, top, left + img_size, top + img_size))
    x = np.asarray(crop, dtype=np.float32) / 255.0
    x = (x - mean) / std
    return x.transpose(2, 0, 1)  # HWC -> CHW


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def classify(models: Models, crops: list[Image.Image]) -> np.ndarray:
    """Score all crops in one run. Returns [n_crops, n_classes] probabilities."""
    mean = np.array(models.mean, dtype=np.float32)
    std = np.array(models.std, dtype=np.float32)
    batch = np.stack([_preprocess(c, models.img_size, mean, std) for c in crops]).astype(np.float32)
    session = models.classifier
    out = session.run(None, {session.get_inputs()[0].name: batch})[0].astype(np.float64)
    # Our export already ends with Softmax ("probabilities"). If a future model gives logits, apply it here.
    already_probs = out.min() >= 0 and np.allclose(out.sum(axis=1), 1.0, atol=1e-3)
    return out if already_probs else _softmax(out)
