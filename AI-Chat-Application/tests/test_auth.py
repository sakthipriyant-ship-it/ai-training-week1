import os
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

API_KEY = os.getenv("APP_API_KEY")


def test_missing_api_key():
    response = client.get("/sessions")

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Invalid API key"
    }


def test_invalid_api_key():
    response = client.get(
        "/sessions",
        headers={"X-API-Key": "wrong-key"}
    )

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Invalid API key"
    }


def test_valid_api_key():
    response = client.get(
        "/sessions",
        headers={"X-API-Key": API_KEY}
    )

    assert response.status_code == 200
    assert isinstance(response.json(), list)