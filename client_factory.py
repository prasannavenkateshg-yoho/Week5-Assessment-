"""
Shared LLM client factory supporting OpenRouter, Groq, Local Ollama, or OpenAI via .env.
Includes automatic 429 retry with exponential backoff.
"""

import os
import time
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIStatusError, APIConnectionError, APITimeoutError


def load_env_files(base_dir: Path | None = None) -> None:
    root = base_dir or Path(__file__).resolve().parent
    env_file = root / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=True)
    else:
        load_dotenv(override=False)


def get_llm_config(base_dir: Path | None = None) -> tuple[str, str, str]:
    load_env_files(base_dir)
    key = (os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    if not key:
        raise EnvironmentError(
            "No API key found. Copy .env.example to .env and set OPENROUTER_API_KEY (OpenRouter, Groq, or 'ollama')."
        )
    model = (os.getenv("OPENROUTER_MODEL") or os.getenv("OPENAI_MODEL") or "openrouter/free").strip()
    base_url = (os.getenv("OPENROUTER_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://openrouter.ai/api/v1").strip()
    return key, model, base_url


def get_llm_client(base_dir: Path | None = None) -> tuple[OpenAI, str]:
    key, model, base_url = get_llm_config(base_dir)
    client = OpenAI(
        api_key=key,
        base_url=base_url,
        default_headers={
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Week5 Weekly Assessment",
        },
    )
    return client, model


def get_request_delay() -> float:
    try:
        return max(0.0, float(os.getenv("OPENROUTER_REQUEST_DELAY", "1.0")))
    except ValueError:
        return 1.0


def chat_completion_with_retry(client: OpenAI, max_retries: int = 4, **kwargs: Any):
    backoff = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except (RateLimitError, APIConnectionError, APITimeoutError):
            if attempt == max_retries:
                raise
            print(f"  [Retry {attempt}/{max_retries}] Waiting {backoff:.1f}s...")
            time.sleep(backoff)
            backoff = min(backoff * 2, 16.0)
        except APIStatusError as exc:
            if exc.status_code in {429, 500, 502, 503, 504} and attempt < max_retries:
                print(f"  [HTTP {exc.status_code}] Waiting {backoff:.1f}s...")
                time.sleep(backoff)
                backoff = min(backoff * 2, 16.0)
            else:
                raise
