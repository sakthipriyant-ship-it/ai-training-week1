import os
import json
import urllib.request
import urllib.error
import logging
import uuid
import time

from io import BytesIO
from dotenv import load_dotenv
from pypdf import PdfReader
from pydantic import BaseModel, Field
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request

load_dotenv()

API_KEY = os.getenv("LLM_API_KEY", "")
URL = os.getenv("LLM_URL", "http://localhost:11434/api/chat")
MODEL = os.getenv("LLM_MODEL", "mistral")

MAX_FILE_SIZE = 2 * 1024 * 1024
MAX_TOKENS = 2000
TIMEOUT = 60
MAX_RETRIES = 1

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger(__name__)

app = FastAPI(title="AI Resume Analyzer")


class AnalysisResult(BaseModel):
    candidate_name: str
    score: float = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str


@app.middleware("http")
async def request_logging(request: Request, call_next):

    request_id = str(uuid.uuid4())

    logger.info(
        f"Request ID: {request_id} | "
        f"{request.method} {request.url.path}"
    )

    response = await call_next(request)

    response.headers["X-Request-ID"] = request_id

    logger.info(
        f"Request ID: {request_id} | "
        f"Status: {response.status_code}"
    )

    return response


def read_resume(filename, content):

    if filename.lower().endswith(".txt"):
        return content.decode("utf-8")

    if filename.lower().endswith(".pdf"):
        reader = PdfReader(BytesIO(content))

        text = ""

        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"

        return text

    raise HTTPException(
        status_code=415,
        detail="Only PDF and TXT files are supported"
    )


def analyze_resume(resume, job_description):

    estimated_tokens = (len(resume) + 3) // 4

    if estimated_tokens > MAX_TOKENS:
        raise HTTPException(
            status_code=413,
            detail="Resume exceeds the estimated token limit"
        )

    prompt = """
You are an AI resume analyzer.

Compare the resume with the job description.

Return JSON in the following format:

{
    "candidate_name": "Candidate name",
    "score": 75,
    "matched_skills": ["Python", "SQL"],
    "missing_skills": ["Git"],
    "reasoning": "Explain the score"
}

Rules:
- Score must be between 0 and 100.
- Use only information available in the resume.
- Do not invent skills or experience.
- Do not use candidate name, gender, age or personal
  background when calculating the score.
- Return only JSON.
"""

    data = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": (
                    f"Resume:\n{resume}\n\n"
                    f"Job Description:\n{job_description}"
                )
            }
        ],
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    headers = {
        "Content-Type": "application/json"
    }

    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    request = urllib.request.Request(
        URL,
        data=json.dumps(data).encode(),
        headers=headers
    )

    for attempt in range(MAX_RETRIES + 1):

        try:
            with urllib.request.urlopen(
                request, timeout=TIMEOUT
            ) as response:

                result = json.loads(response.read())

            content = result["message"]["content"]

            analysis = AnalysisResult.model_validate_json(
                content
            )

            output = analysis.model_dump()

            input_tokens = result.get("prompt_eval_count", 0)
            output_tokens = result.get("eval_count", 0)

            output["token_usage"] = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens
            }

            output["estimated_cost_usd"] = 0.0

            return output

        except urllib.error.HTTPError as error:

            if error.code == 429:
                status = 503
                message = (
                    "LLM rate limit reached. "
                    "Please try again later."
                )

            else:
                status = 502
                message = "LLM service returned an error."

        except TimeoutError:

            status = 503
            message = "LLM request timed out. Please try again."

        except urllib.error.URLError as error:

            status = 503

            if isinstance(error.reason, TimeoutError):
                message = (
                    "LLM request timed out. Please try again."
                )

            else:
                message = "LLM service is unavailable."

        except (ValueError, KeyError, TypeError) as error:

            status = 502
            message = "LLM returned an invalid JSON response."

        logger.warning(
            f"Attempt {attempt + 1}: {message}"
        )

        if attempt < MAX_RETRIES:
            time.sleep(2)

    raise HTTPException(
        status_code=status,
        detail=message
    )


@app.get("/health")
def health():

    return {"status": "healthy"}


@app.post("/analyze")
def analyze(
    job_description: str = Form(
        ...,
        examples=[
            "Required skills: Python, SQL, FastAPI and Git."
        ]
    ),
    resume_file: UploadFile | None = File(None),
    resume_text: str = Form(
        "",
        examples=[
            "Arun Kumar has 2 years of experience in Python."
        ]
    )
):

    if not job_description.strip():
        raise HTTPException(
            status_code=400,
            detail="Job description cannot be empty"
        )

    if resume_file is not None:

        filename = resume_file.filename or ""

        if not filename.lower().endswith((".pdf", ".txt")):
            raise HTTPException(
                status_code=415,
                detail="Only PDF and TXT files are supported"
            )

        content = resume_file.file.read(MAX_FILE_SIZE + 1)

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="File size must not exceed 2 MB"
            )

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Resume file is empty"
            )

        try:
            resume = read_resume(filename, content)

        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Unable to read resume file"
            )

    else:
        resume = resume_text

    if not resume.strip():
        raise HTTPException(
            status_code=400,
            detail="Resume cannot be empty"
        )

    try:
        return analyze_resume(resume, job_description)

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Unable to analyze resume"
        )