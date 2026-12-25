# AI Chat Application

## Project Overview

This project is an AI chat application built using FastAPI, PostgreSQL and an LLM API. It supports streaming responses, session-based conversation history, API key authentication, rate limiting and token usage tracking.

## Architecture

Frontend (HTML, CSS, JavaScript)
→ FastAPI Backend
→ PostgreSQL Database and OpenRouter LLM API

The frontend sends user messages to the backend. The backend loads conversation history from PostgreSQL, applies a sliding window and sends the messages to the LLM. The response is streamed to the frontend and the completed answer is stored in the database.

## Technologies Used

- Python
- FastAPI
- PostgreSQL
- SQLAlchemy
- OpenAI SDK
- OpenRouter
- Tenacity
- HTML, CSS and JavaScript
- Pytest

## Project Structure

```
py3/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── database.py
│   ├── llm.py
│   └── rate_limit.py
├── frontend/
│   └── index.html
├── tests/
│   ├── test_auth.py
│   ├── test_sessions.py
│   ├── test_streaming.py
│   ├── test_history.py
│   └── test_rate_limit.py
├── .env.example
├── .gitignore
└── README.md
```

## Setup

Install the required packages:

```bash
pip install fastapi uvicorn sqlalchemy psycopg2-binary python-dotenv openai tenacity pytest pytest-cov httpx
```

Create a `.env` file using `.env.example` as a reference.

```
DATABASE_URL=your_postgresql_connection_string
APP_API_KEY=your_application_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
LLM_MODEL=liquid/lfm-3-1.7b:free
```

Do not commit the `.env` file to GitHub.

## Run the Application

Create the database tables:

```bash
py -m app.database
```

Start the backend:

```bash
py -m uvicorn app.main:app --reload
```

Start the frontend in another terminal:

```bash
py -m http.server 5500 --directory frontend
```

Frontend: http://127.0.0.1:5500

API documentation: http://127.0.0.1:8000/docs

Enter the application API key in the frontend settings field and connect.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | /sessions | Create a session |
| GET | /sessions | List sessions |
| GET | /sessions/{id}/messages | Retrieve conversation history |
| DELETE | /sessions/{id} | Delete a session |
| POST | /sessions/{id}/chat | Stream an AI response |
| GET | /sessions/{id}/usage | Retrieve token usage and cost |

All application endpoints require the X-API-Key header.

## Rate Limiting

Each API key is allowed a maximum of 20 chat requests per hour. The 21st request returns HTTP 429 with a Retry-After header.

## Conversation Memory

Conversation history is stored in PostgreSQL. A sliding window of 2000 estimated or recorded tokens is used to limit the history sent to the LLM.

## Error Handling

Tenacity retries supported temporary LLM connection and API errors up to three attempts when establishing the stream. If generation fails, a friendly error message is displayed. Interrupted streams are not automatically restarted.

## Token and Cost Tracking

Input tokens, output tokens and reported cost are tracked for each session. The application uses a free LLM model and limits generated output to 500 tokens per request. Usage tracking depends on the information returned by the provider.

## Testing

Run the automated tests:

```bash
py -m pytest tests/ -v --cov=app --cov-report=term-missing --cov-fail-under=80
```

Test results:

- Total tests: 8
- Passed: 8
- Failed: 0
- Code coverage: 87.01%
- Required coverage: 80%

The tests use PostgreSQL and mocked LLM responses.

## Conclusion

The application supports streaming AI responses, persistent conversation history, session isolation, API key authentication, rate limiting and usage tracking. All eight automated tests passed, and the application achieved the required code coverage.