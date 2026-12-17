# tuoicay-ai

AI server for "Trạm Vườn": finds leaves in a photo (YOLO26n) and scores leaf diseases
(EfficientNet-B0), with ONNX Runtime. Called by `tuoicay-api` (`AI_MODE=http`).

## Setup (once)

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 is used because onnxruntime has no wheel for very new Pythons.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements-dev.txt
```

Put the model files in `models/` (gitignored):

| File | From |
| --- | --- |
| `leaf_detector.onnx` | Colab `train_detector.py` (`MyDrive/tuoicay_ai`) |
| `leaf_disease_model.onnx` | Colab `export_onnx.py` (15 classes; old 10-class tomato model in `DetectDisease/main/assets/`) |
| `leaf_labels.json` or `labels.json` | same place as the disease model |

The class order is read from the labels file, so a new model needs no code change.

## Run

```bash
.venv/bin/uvicorn app.main:app --port 8000
curl localhost:8000/health
curl -F image=@../tuoicay-web/prototype/assets/leaves/tomato_late_blight_1.jpg localhost:8000/predict
```

`POST /predict` (multipart field `image`, JPEG/PNG ≤ 10 MB) returns:

```json
{"modelVersion": "v1-15cls", "width": 900, "height": 675, "brightness": 134.8, "leavesFound": 13,
 "leaves": [{"x1": 314, "y1": 65, "x2": 602, "y2": 291, "score": 0.93,
             "probs": {"Tomato_Late_blight": 0.83, "...": 0.0}}]}
```

- `leavesFound` = leaves found before filtering; `leaves` = scored leaves (short side ≥ 32 px, best 12).
- Unreadable image → 400, bigger than 10 MB → 413.
- No thresholds or votes here: tuoicay-api applies them with each user's settings.
- Use the Colab models (`colab_train.ipynb` + `export_onnx.py`): the detector finds tomato, pepper and potato leaves.
  The old Android `leaf_detector.onnx` finds **tomato only**, so pepper/potato photos get no leaves.

## Settings (environment variables)

| Name | Default |
| --- | --- |
| `MODELS_DIR` | `./models` |
| `MODEL_VERSION` | `v1-15cls` (max 20 chars) |
| `DETECTOR_FILE`, `CLASSIFIER_FILE`, `LABELS_FILE` | file names in `MODELS_DIR` |
| `DET_CONF`, `LEAF_MIN_SIDE`, `MAX_LEAVES` | `0.25`, `32`, `12` |

## Test

```bash
.venv/bin/pytest -q
```
