import json
import os

import httpx
from dotenv import load_dotenv

from build_system_prompt import SYSTEM_PROMPT_TEMPLATE, build_system_prompt
from search import search

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY")


def ask_model(system_prompt: str, user_query: str):
    """Send the prompt to Ollama and yield the answer piece by piece as it streams."""
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ],
        "think": False,
        "stream": True,
    }
    headers = {"Authorization": f"Bearer {OLLAMA_API_KEY}"} if OLLAMA_API_KEY else {}
    with httpx.stream(
        "POST", f"{OLLAMA_URL}/api/chat", json=payload, headers=headers, timeout=300
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            yield chunk.get("message", {}).get("content", "")


def run_cli(top_k: int = 5):
    print(f"Which Movie Was That? (model: {OLLAMA_MODEL})")
    while True:
        try:
            user_query = input("\nDescribe the movie (or 'exit' to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_query:
            continue
        if user_query.lower() == "exit":
            break

        results = search(user_query, top_k=top_k)
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(candidates=build_system_prompt(results))

        try:
            for piece in ask_model(system_prompt, user_query):
                print(piece, end="", flush=True)
            print()
        except (httpx.HTTPError, RuntimeError) as e:
            print(f"\nModel error: {e}")


if __name__ == "__main__":
    run_cli()
