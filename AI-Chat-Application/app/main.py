import os
from dotenv import load_dotenv
from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import APIKeyHeader
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import text

from app.database import (
    engine, load_history, save_message, update_usage
)
from app.llm import stream_response
from app.rate_limit import check_rate_limit

load_dotenv()

app = FastAPI(title="AI Chat Application")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key"],
    expose_headers=["Retry-After"]
)

API_KEY = os.getenv("APP_API_KEY")

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


def verify_api_key(api_key: str = Depends(api_key_header)):
    if not API_KEY or api_key != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    return api_key


@app.post("/sessions", status_code=201)
def create_session(api_key: str = Depends(verify_api_key)):
    with engine.begin() as connection:

        result = connection.execute(text("""
            INSERT INTO sessions DEFAULT VALUES
            RETURNING id, created_at
        """))

        session = result.mappings().one()

        return dict(session)


@app.get("/sessions")
def list_sessions(api_key: str = Depends(verify_api_key)):
    with engine.connect() as connection:

        result = connection.execute(text("""
            SELECT id, created_at
            FROM sessions
            ORDER BY id DESC
        """))

        return [dict(row) for row in result.mappings()]


@app.get("/sessions/{id}/messages")
def get_messages(id: int, api_key: str = Depends(verify_api_key)):
    with engine.connect() as connection:

        session = connection.execute(
            text("SELECT id FROM sessions WHERE id = :id"),
            {"id": id}
        ).first()

        if session is None:
            raise HTTPException(
                status_code=404,
                detail="Session not found"
            )

        result = connection.execute(text("""
            SELECT id, session_id, role, content,
                   tokens, created_at
            FROM messages
            WHERE session_id = :id
            ORDER BY id
        """), {"id": id})

        return [dict(row) for row in result.mappings()]


@app.delete("/sessions/{id}")
def delete_session(id: int, api_key: str = Depends(verify_api_key)):
    with engine.begin() as connection:

        result = connection.execute(text("""
            DELETE FROM sessions WHERE id = :id
        """), {"id": id})

        if result.rowcount == 0:
            raise HTTPException(
                status_code=404,
                detail="Session not found"
            )

    return {"message": "Session deleted successfully"}


@app.post("/sessions/{id}/chat")
def chat(
    id: int,
    request: ChatRequest,
    api_key: str = Depends(verify_api_key)
):
    with engine.connect() as connection:

        session = connection.execute(
            text("SELECT id FROM sessions WHERE id = :id"),
            {"id": id}
        ).first()

        if session is None:
            raise HTTPException(
                status_code=404,
                detail="Session not found"
            )

    check_rate_limit(api_key)

    user_tokens = max(1, (len(request.message) + 3) // 4)

    save_message(
        id,
        "user",
        request.message,
        user_tokens
    )

    history = load_history(id)

    def generate():
        answer = ""
        input_tokens = None
        output_tokens = None
        cost = 0.0

        try:
            stream = stream_response(history)

            for chunk in stream:

                if chunk.choices:
                    content = chunk.choices[0].delta.content

                    if content:
                        answer += content
                        yield content

                if chunk.usage:
                    input_tokens = chunk.usage.prompt_tokens
                    output_tokens = chunk.usage.completion_tokens
                    cost = getattr(chunk.usage, "cost", None) or 0.0

            if answer:

                message_tokens = output_tokens

                if message_tokens is None:
                    message_tokens = max(
                        1, (len(answer) + 3) // 4
                    )

                save_message(
                    id,
                    "assistant",
                    answer,
                    message_tokens
                )

            if input_tokens is not None and output_tokens is not None:

                update_usage(
                    id,
                    input_tokens,
                    output_tokens,
                    cost
                )

            print("Session ID:", id)
            print("Input tokens:", input_tokens)
            print("Output tokens:", output_tokens)

            if input_tokens is not None and output_tokens is not None:
                print("Total tokens:", input_tokens + output_tokens)
            else:
                print("Total tokens: Not reported")

            print("Cost (USD):", cost)

        except Exception as error:
            print("Chat error:", type(error).__name__)

            yield "\nUnable to complete the response. Please try again."

    return StreamingResponse(
        generate(),
        media_type="text/plain"
    )


@app.get("/sessions/{id}/usage")
def get_usage(id: int, api_key: str = Depends(verify_api_key)):
    with engine.connect() as connection:

        result = connection.execute(text("""
            SELECT id AS session_id,
                   input_tokens,
                   output_tokens,
                   input_tokens + output_tokens AS total_tokens,
                   total_cost
            FROM sessions
            WHERE id = :id
        """), {"id": id}).mappings().first()

        if result is None:
            raise HTTPException(
                status_code=404,
                detail="Session not found"
            )

        return dict(result)