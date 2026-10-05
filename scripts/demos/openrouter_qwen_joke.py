"""Request one short joke via OpenRouter (hello-world test; not ParetoScan research).

Requires OPENROUTER_API_KEY in .env. Model id from OPENROUTER_MODEL (see .env.example).
Run: uv run python scripts/demos/openrouter_qwen_joke.py
"""

import json
import os
import urllib.request

from paretoscan.proxy_benchmark_datasets import load_repo_dotenv

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "qwen/qwen3.8-27b:free"


def main() -> None:
    """Make one OpenRouter chat completion request and print a short joke."""
    load_repo_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not set. Add it to .env (see .env.example).")
    model = os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

    url = f"{OPENROUTER_BASE_URL}/chat/completions"
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "Tell me one short joke (2-3 sentences max).",
            }
        ],
        "max_tokens": 150,
        "temperature": 0.7,
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))

    if payload.get("error"):
        err = payload["error"]
        raise RuntimeError(err.get("message") or str(err))

    message = (payload.get("choices") or [{}])[0].get("message") or {}
    joke = (message.get("content") or "").strip()

    if not joke:
        raise RuntimeError(f"No joke content returned: {payload}")

    print(joke)


if __name__ == "__main__":
    main()
