import uuid
import hashlib
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.main import app
from app.database import engine

client = TestClient(app)


def test_mocked_streaming():

    api_key = "test-" + uuid.uuid4().hex
    key_hash = hashlib.sha256(api_key.encode()).hexdigest()

    headers = {"X-API-Key": api_key}

    session_id = None

    chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="Hello ")
                )
            ],
            usage=None
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="World")
                )
            ],
            usage=None
        ),
        SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=5,
                cost=0.0
            )
        )
    ]

    try:
        with patch("app.main.API_KEY", api_key):

            response = client.post(
                "/sessions",
                headers=headers
            )

            assert response.status_code == 201

            session_id = response.json()["id"]

            with patch(
                "app.main.stream_response",
                return_value=iter(chunks)
            ) as mock_stream:

                response = client.post(
                    f"/sessions/{session_id}/chat",
                    headers=headers,
                    json={"message": "Hello"}
                )

                assert response.status_code == 200
                assert response.text == "Hello World"

                mock_stream.assert_called_once_with([
                    {
                        "role": "user",
                        "content": "Hello"
                    }
                ])

            history = client.get(
                f"/sessions/{session_id}/messages",
                headers=headers
            )

            assert history.status_code == 200

            messages = history.json()

            assert len(messages) == 2
            assert messages[0]["role"] == "user"
            assert messages[0]["content"] == "Hello"

            assert messages[1]["role"] == "assistant"
            assert messages[1]["content"] == "Hello World"

            usage = client.get(
                f"/sessions/{session_id}/usage",
                headers=headers
            )

            assert usage.status_code == 200

            data = usage.json()

            assert data["input_tokens"] == 10
            assert data["output_tokens"] == 5
            assert data["total_tokens"] == 15
            assert data["total_cost"] == 0

            with patch(
                "app.main.stream_response",
                side_effect=Exception("LLM unavailable")
            ):

                response = client.post(
                    f"/sessions/{session_id}/chat",
                    headers=headers,
                    json={"message": "Test error"}
                )

                assert response.status_code == 200

                assert "Unable to complete the response" in response.text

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