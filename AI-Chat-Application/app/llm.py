import os
from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, APITimeoutError
from openai import RateLimitError, InternalServerError
from tenacity import retry, stop_after_attempt
from tenacity import wait_exponential, retry_if_exception_type

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    timeout=30.0,
    max_retries=0
)

MODEL = os.getenv("LLM_MODEL")


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=4),
    retry=retry_if_exception_type((
        APIConnectionError,
        APITimeoutError,
        RateLimitError,
        InternalServerError
    )),
    reraise=True
)
def stream_response(messages):
    return client.chat.completions.create(
        model=MODEL,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=500
    )


if __name__ == "__main__":
    messages = [
        {"role": "user", "content": "What is Artificial Intelligence?"}
    ]

    for chunk in stream_response(messages):
        if chunk.choices:
            content = chunk.choices[0].delta.content

            if content:
                print(content, end="", flush=True)

        if chunk.usage:
            print("\n\nInput tokens:", chunk.usage.prompt_tokens)
            print("Output tokens:", chunk.usage.completion_tokens)
            print("Total tokens:", chunk.usage.total_tokens)