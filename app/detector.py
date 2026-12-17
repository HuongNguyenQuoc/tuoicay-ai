"""Leaf detector (YOLO26n ONNX). Port of the old ai/detector.py (the Android LeafDetector.kt does the same)."""
import numpy as np
import onnxruntime as ort
from PIL import Image

from app import config

PAD_COLOR = (114, 114, 114)  # grey fill of the letterbox, same as at training time
CROP_CLASS = 0               # class 0 = crop leaf (tomato/pepper/potato), class 1 = other plant
CROP_PAD = 0.1               # crop 10% wider on each side, so the leaf edges are not cut

Box = tuple[int, int, int, int]  # x1, y1, x2, y2 on the original image


def detect(session: ort.InferenceSession, image: Image.Image) -> list[tuple[Box, float]]:
    """Return crop leaves as (box, score), best score first."""
    size = config.DET_SIZE
    w, h = image.size

    # Letterbox: keep the aspect ratio, long side = 640, paste in the center of a grey 640x640 square
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), PAD_COLOR)
    canvas.paste(image.resize((nw, nh), Image.BILINEAR), (px, py))
    x = (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]  # [1, 3, 640, 640] RGB

    # Output [1, 300, 6]: x0, y0, x1, y1 (640-space), score, class
    out = session.run(None, {session.get_inputs()[0].name: x})[0][0]
    leaves = []
    for x0, y0, x1, y1, score, cls in out:
        if score < config.DET_CONF or int(cls) != CROP_CLASS:
            continue
        box = (max(0, round((x0 - px) / scale)), max(0, round((y0 - py) / scale)),
               min(w, round((x1 - px) / scale)), min(h, round((y1 - py) / scale)))
        if box[2] > box[0] and box[3] > box[1]:
            leaves.append((box, float(score)))
    return sorted(leaves, key=lambda leaf: -leaf[1])


def leaf_crop_box(box: Box, size: tuple[int, int]) -> Box:
    """Square around the leaf box, side = long side * 1.2, pushed inside the image.
    The classifier center-crops, so a tight crop would cut the tips of long leaves."""
    x0, y0, x1, y1 = box
    w, h = size
    side = max(x1 - x0, y1 - y0) * (1 + 2 * CROP_PAD)
    side = min(side, w, h)
    cx = min(max((x0 + x1) / 2, side / 2), w - side / 2)
    cy = min(max((y0 + y1) / 2, side / 2), h - side / 2)
    return round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2)
