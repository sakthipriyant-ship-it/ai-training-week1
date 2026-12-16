import json
import importlib

from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

api = importlib.import_module("1w4Day5Task2")
client = TestClient(api.app)

job = "Required skills: Python, SQL and FastAPI."

resume = "Arun Kumar knows Python, SQL and FastAPI."

result = {
    "candidate_name": "Arun Kumar",
    "score": 100,
    "matched_skills": ["Python", "SQL", "FastAPI"],
    "missing_skills": [],
    "reasoning": "All required skills are matched."
}


def mock_response(content):
    response = MagicMock()

    response.read.return_value = json.dumps({
        "message": {"content": content},
        "prompt_eval_count": 100,
        "eval_count": 50
    }).encode()

    response.__enter__.return_value = response

    return response


def test_success():
    with patch.object(
        api.urllib.request, "urlopen",
        return_value=mock_response(json.dumps(result))
    ):
        response = client.post(
            "/analyze",
            data={
                "job_description": job,
                "resume_text": resume
            }
        )

    assert response.status_code == 200
    assert response.json()["score"] == 100


def test_invalid_json_then_success():
    with patch.object(
        api.urllib.request, "urlopen",
        side_effect=[
            mock_response("Invalid JSON"),
            mock_response(json.dumps(result))
        ]
    ) as mocked_llm:

        response = client.post(
            "/analyze",
            data={
                "job_description": job,
                "resume_text": resume
            }
        )

    assert response.status_code == 200
    assert mocked_llm.call_count == 2


def test_empty_file():
    response = client.post(
        "/analyze",
        data={"job_description": job},
        files={
            "resume_file": ("empty.txt", b"", "text/plain")
        }
    )

    assert response.status_code == 400


def test_wrong_file_type():
    response = client.post(
        "/analyze",
        data={"job_description": job},
        files={
            "resume_file": ("resume.csv", b"Python,SQL", "text/csv")
        }
    )

    assert response.status_code == 415