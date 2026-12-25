import uuid
import hashlib
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient
from sqlalchemy import text
from app.database import engine
from app.main import app

client = TestClient(app)


def test_rate_limit():
    api_key = "test-" + uuid.uuid4().hex
    key_hash = hashlib.sha256(api_key.encode()).hexdigest()

    headers = {"X-API-Key": api_key}
    session_id = None

    chunk = SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content="Test response")
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            cost=0.0
        )
    )

    try:
        with patch("app.main.API_KEY", api_key):
            with patch(
                "app.main.stream_response",
                side_effect=lambda messages: iter([chunk])
            ):
                response = client.post(
                    "/sessions",
                    headers=headers
                )

                assert response.status_code == 201
                session_id = response.json()["id"]

                for i in range(1, 22):
                    response = client.post(
                        f"/sessions/{session_id}/chat",
                        headers=headers,
                        json={"message": "Hello"}
                    )

                    print(f"Request {i}: {response.status_code}")

                    if i <= 20:
                        assert response.status_code == 200
                        assert response.text == "Test response"
                    else:
                        assert response.status_code == 429
                        assert response.json() == {
                            "detail": "Rate limit exceeded"
                        }

                        print("Response:", response.json())
                        print(
                            "Retry-After:",
                            response.headers["Retry-After"]
                        )

                        assert int(
                            response.headers["Retry-After"]
                        ) > 0

        print("Rate limiting API test passed")

    finally:
        with engine.begin() as connection:
            if session_id is not None:
                connection.execute(text("""
                    DELETE FROM sessions WHERE id = :id
                """), {"id": session_id})

            connection.execute(text("""
                DELETE FROM rate_limits
                WHERE api_key = :api_key
            """), {"api_key": key_hash})


if __name__ == "__main__":
    test_rate_limit()