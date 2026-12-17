import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.detector import leaf_crop_box
from app.main import app

SAMPLES = Path(__file__).resolve().parents[2] / "tuoicay-web" / "prototype" / "assets" / "leaves"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def jpeg(color, size=(320, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def post(client, data: bytes, name="photo.jpg", mime="image/jpeg"):
    return client.post("/predict", files={"image": (name, data, mime)})


def check_contract(body: dict, class_count: int):
    assert set(body) == {"modelVersion", "width", "height", "brightness", "leavesFound", "leaves"}
    assert isinstance(body["modelVersion"], str) and len(body["modelVersion"]) <= 20
    assert 0 <= body["brightness"] <= 255
    assert body["leavesFound"] >= len(body["leaves"])
    assert len(body["leaves"]) <= 12
    scores = [leaf["score"] for leaf in body["leaves"]]
    assert scores == sorted(scores, reverse=True)
    for leaf in body["leaves"]:
        assert 0 <= leaf["x1"] < leaf["x2"] <= body["width"]
        assert 0 <= leaf["y1"] < leaf["y2"] <= body["height"]
        assert len(leaf["probs"]) == class_count
        assert abs(sum(leaf["probs"].values()) - 1) < 1e-3


def test_plain_image_has_contract_shape(client):
    response = post(client, jpeg((120, 160, 90)))
    assert response.status_code == 200
    body = response.json()
    assert (body["width"], body["height"]) == (320, 240)
    check_contract(body, client.get("/health").json()["classes"])


def test_dark_image_still_returns_brightness(client):
    body = post(client, jpeg((5, 5, 5))).json()
    assert body["brightness"] < 35  # the API will say "too_dark"


def test_png_works(client):
    buf = io.BytesIO()
    Image.new("RGB", (100, 80), (200, 200, 200)).save(buf, "PNG")
    response = post(client, buf.getvalue(), "photo.png", "image/png")
    assert response.status_code == 200
    assert response.json()["width"] == 100


def test_exif_rotation_swaps_width_and_height(client):
    buf = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: rotate 90 degrees
    Image.new("RGB", (320, 240), (100, 150, 100)).save(buf, "JPEG", exif=exif)
    body = post(client, buf.getvalue()).json()
    assert (body["width"], body["height"]) == (240, 320)


def test_not_an_image_is_400(client):
    response = post(client, b"hello, I am not a photo")
    assert response.status_code == 400
    assert "Cannot read image" in response.json()["detail"]


def test_empty_file_is_400(client):
    assert post(client, b"").status_code == 400


def test_missing_field_is_4xx(client):
    assert client.post("/predict").status_code == 422


def test_crop_box_is_square_and_inside_image():
    assert leaf_crop_box((100, 100, 200, 150), (1000, 1000)) == (90, 65, 210, 185)  # 100 * 1.2 = 120
    x0, y0, x1, y1 = leaf_crop_box((0, 0, 50, 300), (400, 300))  # leaf at the edge, pushed inside
    assert x0 >= 0 and y0 >= 0 and x1 <= 400 and y1 <= 300


@pytest.mark.skipif(not SAMPLES.is_dir(), reason="sample photos not found")
def test_real_leaf_photo_finds_leaves(client):
    body = post(client, (SAMPLES / "tomato_late_blight_1.jpg").read_bytes()).json()
    check_contract(body, client.get("/health").json()["classes"])
    assert len(body["leaves"]) >= 1
