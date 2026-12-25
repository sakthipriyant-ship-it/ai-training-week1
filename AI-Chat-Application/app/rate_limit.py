import hashlib
import math
from datetime import datetime, timezone
from fastapi import HTTPException
from sqlalchemy import text
from app.database import engine

MAX_MESSAGES = 20


def check_rate_limit(api_key):
    key_hash = hashlib.sha256(api_key.encode()).hexdigest()

    with engine.begin() as connection:

        connection.execute(text("""
            SELECT pg_advisory_xact_lock(hashtext(:api_key))
        """), {"api_key": key_hash})

        result = connection.execute(text("""
            SELECT COUNT(*) AS total,
                   MIN(created_at) AS oldest
            FROM rate_limits
            WHERE api_key = :api_key
            AND created_at > CURRENT_TIMESTAMP - INTERVAL '1 hour'
        """), {"api_key": key_hash}).mappings().one()

        if result["total"] >= MAX_MESSAGES:

            elapsed = (
                datetime.now(timezone.utc) - result["oldest"]
            ).total_seconds()

            retry_after = max(1, math.ceil(3600 - elapsed))

            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded",
                headers={"Retry-After": str(retry_after)}
            )

        connection.execute(text("""
            INSERT INTO rate_limits (api_key)
            VALUES (:api_key)
        """), {"api_key": key_hash})