from sqlalchemy import text
from app.database import engine, save_message, load_history


def test_sliding_window():

    with engine.begin() as connection:

        result = connection.execute(text("""
            INSERT INTO sessions DEFAULT VALUES
            RETURNING id
        """))

        session_id = result.scalar_one()

    try:
        for i in range(1, 7):

            save_message(
                session_id,
                "user",
                f"Test message {i}",
                500
            )

        history = load_history(
            session_id,
            max_tokens=2000
        )

        assert len(history) == 4

        assert history[0]["content"] == "Test message 3"

        assert history[-1]["content"] == "Test message 6"

    finally:
        with engine.begin() as connection:

            connection.execute(text("""
                DELETE FROM sessions WHERE id = :id
            """), {"id": session_id})


if __name__ == "__main__":
    test_sliding_window()
    print("Sliding window test passed")