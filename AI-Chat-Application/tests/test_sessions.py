import os
from fastapi.testclient import TestClient
from app.main import app
from app.database import save_message

client = TestClient(app)

headers = {
    "X-API-Key": os.getenv("APP_API_KEY")
}


def test_session_isolation():

    response1 = client.post("/sessions", headers=headers)
    response2 = client.post("/sessions", headers=headers)

    assert response1.status_code == 201
    assert response2.status_code == 201

    session1 = response1.json()["id"]
    session2 = response2.json()["id"]

    try:
        assert session1 != session2

        save_message(
            session1,
            "user",
            "My name is Arun",
            5
        )

        save_message(
            session2,
            "user",
            "My name is Ravi",
            5
        )

        history1 = client.get(
            f"/sessions/{session1}/messages",
            headers=headers
        )

        history2 = client.get(
            f"/sessions/{session2}/messages",
            headers=headers
        )

        assert history1.status_code == 200
        assert history2.status_code == 200

        assert len(history1.json()) == 1
        assert len(history2.json()) == 1

        assert history1.json()[0]["content"] == "My name is Arun"
        assert history2.json()[0]["content"] == "My name is Ravi"

    finally:
        client.delete(
            f"/sessions/{session1}",
            headers=headers
        )

        client.delete(
            f"/sessions/{session2}",
            headers=headers
        )


def test_delete_session():

    response = client.post("/sessions", headers=headers)

    assert response.status_code == 201

    session_id = response.json()["id"]

    response = client.delete(
        f"/sessions/{session_id}",
        headers=headers
    )

    assert response.status_code == 200

    assert response.json() == {
        "message": "Session deleted successfully"
    }

    response = client.get(
        f"/sessions/{session_id}/messages",
        headers=headers
    )

    assert response.status_code == 404

    response = client.delete(
        f"/sessions/{session_id}",
        headers=headers
    )

    assert response.status_code == 404

    response = client.get(
        f"/sessions/{session_id}/usage",
        headers=headers
    )

    assert response.status_code == 404

    response = client.post(
        f"/sessions/{session_id}/chat",
        headers=headers,
        json={"message": "Hello"}
    )

    assert response.status_code == 404