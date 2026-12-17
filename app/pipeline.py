"""analyze(): photo bytes -> dict in the shape tuoicay-api expects (see AI_CONTEXT.md section 4).
No thresholds, votes, LCD text or mist mode here: the API does that with each user's settings."""
import io

import numpy as np
from PIL import Image, ImageOps

from app import config
from app.classifier import classify
from app.detector import detect, leaf_crop_box
from app.models import Models


class BadImageError(ValueError):
    """The uploaded bytes are not an image we can read -> HTTP 400."""


def open_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        image.load()  # really decode now, so a broken file fails here
        image = ImageOps.exif_transpose(image)  # phone photos: apply the EXIF rotation
        return image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise BadImageError(f"Cannot read image: {e}") from e


def brightness(image: Image.Image) -> float:
    """Mean of the HSV V channel (0-255) on a 64x64 copy. Same as old predict.py brightness()."""
    return float(np.asarray(image.resize((64, 64)).convert("HSV"))[..., 2].mean())


def analyze(models: Models, data: bytes) -> dict:
    image = open_image(data)
    w, h = image.size

    found = detect(models.detector, image)
    # Drop tiny leaves (blurry for the classifier), keep the best MAX_LEAVES
    leaves = [(box, score) for box, score in found
              if min(box[2] - box[0], box[3] - box[1]) >= config.LEAF_MIN_SIDE][:config.MAX_LEAVES]

    result_leaves = []
    if leaves:
        probs = classify(models, [image.crop(leaf_crop_box(box, image.size)) for box, _ in leaves])
        for (box, score), p in zip(leaves, probs):
            result_leaves.append({
                "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                "score": round(score, 4),
                "probs": {code: round(float(v), 6) for code, v in zip(models.class_codes, p)},
            })

    return {
        "modelVersion": config.MODEL_VERSION,
        "width": w,
        "height": h,
        "brightness": round(brightness(image), 2),
        "leavesFound": len(found),
        "leaves": result_leaves,
    }
