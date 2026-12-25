import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

engine = create_engine(DATABASE_URL, pool_pre_ping=True)


def create_tables():
    with engine.begin() as connection:

        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS sessions (
                id SERIAL PRIMARY KEY,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
            )
        """))

        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS messages (
                id SERIAL PRIMARY KEY,
                session_id INTEGER NOT NULL REFERENCES sessions(id)
                    ON DELETE CASCADE,
                role VARCHAR(20) NOT NULL,
                content TEXT NOT NULL,
                tokens INTEGER DEFAULT 0,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
            )
        """))

        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS rate_limits (
                id SERIAL PRIMARY KEY,
                api_key TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
            )
        """))

        connection.execute(text("""
            ALTER TABLE sessions
            ADD COLUMN IF NOT EXISTS input_tokens BIGINT DEFAULT 0,
            ADD COLUMN IF NOT EXISTS output_tokens BIGINT DEFAULT 0,
            ADD COLUMN IF NOT EXISTS total_cost NUMERIC(16, 10) DEFAULT 0
        """))

    print("Sessions table created successfully")
    print("Messages table created successfully")
    print("Rate limits table created successfully")
    print("Usage tracking columns created successfully")


def load_history(session_id, max_tokens=2000):
    with engine.connect() as connection:

        result = connection.execute(text("""
            SELECT role, content, tokens
            FROM messages
            WHERE session_id = :session_id
            ORDER BY id
        """), {"session_id": session_id})

        messages = result.mappings().all()

    history = []
    total_tokens = 0

    for message in reversed(messages):

        tokens = message["tokens"] or 0

        if total_tokens + tokens > max_tokens:
            break

        history.insert(0, {
            "role": message["role"],
            "content": message["content"]
        })

        total_tokens += tokens

    return history


def save_message(session_id, role, content, tokens):
    with engine.begin() as connection:

        connection.execute(text("""
            INSERT INTO messages (
                session_id, role, content, tokens
            )
            VALUES (
                :session_id, :role, :content, :tokens
            )
        """), {
            "session_id": session_id,
            "role": role,
            "content": content,
            "tokens": tokens
        })


def update_usage(session_id, input_tokens, output_tokens, cost):
    with engine.begin() as connection:

        connection.execute(text("""
            UPDATE sessions
            SET input_tokens = input_tokens + :input_tokens,
                output_tokens = output_tokens + :output_tokens,
                total_cost = total_cost + :cost
            WHERE id = :session_id
        """), {
            "session_id": session_id,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost
        })


if __name__ == "__main__":
    create_tables()