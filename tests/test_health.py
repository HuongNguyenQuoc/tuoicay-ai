from fastapi.testclient import TestClient

from app.main import app


def test_health_loads_models():
    with TestClient(app) as client:  # "with" runs the startup (lifespan) code
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["detector"] is True and body["classifier"] is True
    assert body["classes"] >= 10
    assert len(body["modelVersion"]) <= 20
