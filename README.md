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
| `leaf_detector.onnx` | `DetectDisease/main/assets/` or Colab `train_detector.py` |
| `leaf_disease_model.onnx` | `DetectDisease/main/assets/` (10 classes) or Colab `export_onnx.py` (15 classes) |
| `leaf_labels.json` or `labels.json` | same place as the disease model |

The class order is read from the labels file, so a new model needs no code change.

## Run

```bash
.venv/bin/uvicorn app.main:app --port 8000
curl localhost:8000/health
```

## Settings (environment variables)

| Name | Default |
| --- | --- |
| `MODELS_DIR` | `./models` |
| `MODEL_VERSION` | `v0-10cls-tomato` (max 20 chars) |
| `DETECTOR_FILE`, `CLASSIFIER_FILE`, `LABELS_FILE` | file names in `MODELS_DIR` |
| `DET_CONF`, `LEAF_MIN_SIDE`, `MAX_LEAVES` | `0.25`, `32`, `12` |

## Test

```bash
.venv/bin/pytest -q
```
