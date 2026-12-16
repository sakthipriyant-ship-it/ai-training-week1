\# AI Resume Analyzer



\## Purpose



This project analyzes resumes based on a given job description using an LLM. It identifies matched skills, missing skills and provides a score with reasoning.



\## Architecture



Resume (PDF, TXT or plain text) → FastAPI → Input Validation → Mistral LLM → Pydantic Validation → JSON Response



\## Setup



Install the required packages:



```bash

py -m pip install fastapi uvicorn python-multipart python-dotenv pypdf pytest pytest-cov httpx

```



The project uses the Mistral model through local Ollama.



\## Environment Configuration



Create a `.env` file using `.env.example`.



```env

LLM\_API\_KEY=

LLM\_URL=http://localhost:11434/api/chat

LLM\_MODEL=mistral

```



The API key is not required for local Ollama.



\## Run Steps



Start Ollama and run the FastAPI application:



```bash

py -m uvicorn 1w4Day5Task2:app --reload

```



Open Swagger UI:



http://127.0.0.1:8000/docs



Health endpoint:



http://127.0.0.1:8000/health



\## Example curl



```bash

curl.exe -X POST "http://127.0.0.1:8000/analyze" -F "resume\_file=@resume\_01.txt" -F "job\_description=Required skills: Python, SQL, FastAPI and Git."

```



The response contains the candidate name, score, matched skills, missing skills, reasoning, token usage and estimated API cost.



\## Testing and Evaluation



```bash

py -m pytest test\_resume\_analyzer.py -v --cov=1w4Day5Task2 --cov-report=term-missing

```



```bash

py 2w4Day5Task1.py

```



| Metric | Result |

|---|---|

| Tests passed | 4/4 |

| Code coverage | 73% |

| Golden resumes | 8 |

| Precision before improvement | 1.00 |

| Precision after improvement | 1.00 |

| Recall before improvement | 0.87 |

| Recall after improvement | 1.00 |

| Extraction accuracy before improvement | 0.88 |

| Extraction accuracy after improvement | 1.00 |

| Average score difference | 0.00 |



The prompt was improved by specifying the exact JSON structure and mandatory skills key.



\## Limitations



\- The LLM may produce incorrect information or invalid JSON.

\- Scanned PDFs without extractable text are not supported.

\- Maximum file size is 2 MB.

\- The estimated resume token limit is 2000.

\- Evaluation was performed on eight synthetic resumes.

\- Consistent scores do not guarantee correct scores.



\## Fairness Note



The scoring prompt instructs the model to ignore candidate names, age, gender and personal background. However, bias may still occur. Scores should be based on relevant skills and experience. A human recruiter should review the results before making any hiring decision.

