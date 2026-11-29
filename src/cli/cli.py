import os
import re

import httpx
import ollama
from dotenv import load_dotenv

from build_system_prompt import MAX_CHUNKS, REFUSAL, SYSTEM_PROMPT_TEMPLATE, build_system_prompt
from search import search

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY")

llm = ollama.Client(
    host=OLLAMA_URL,
    headers={"Authorization": f"Bearer {OLLAMA_API_KEY}"} if OLLAMA_API_KEY else None,
    timeout=300,
)


def ask_model(system_prompt: str, user_query: str) -> str:
    """Send the prompt to the model through the ollama library and return the answer text."""
    response = llm.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ],
        think=False,
        options={"temperature": 0},
    )
    return response.message.content or ""


def check_answer(answer: str, num_sources: int) -> str:
    """Accept the model's answer only if it is a clean refusal or cites real sources.

    Anything else (empty text, no citations, a citation like [7] when there are only
    5 sources) is replaced by the refusal, so the user never sees an unsupported answer.
    """
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()

    if not answer or REFUSAL in answer:
        return REFUSAL

    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    if not cited or not cited <= set(range(1, num_sources + 1)):
        return REFUSAL

    return answer


def answer_query(user_query: str, top_k: int = MAX_CHUNKS) -> str:
    """Retrieve -> build prompt -> call model -> check output."""
    results = search(user_query, top_k=top_k)
    num_sources = min(len(results.groups), MAX_CHUNKS)
    if num_sources == 0:
        return REFUSAL

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(candidates=build_system_prompt(results))
    return check_answer(ask_model(system_prompt, user_query), num_sources)


def run_cli():
    print(f"Which Movie Was That? (model: {OLLAMA_MODEL} @ {OLLAMA_URL})")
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

        try:
            print(answer_query(user_query))
        except (ollama.ResponseError, httpx.HTTPError, ConnectionError) as e:
            print(f"Model error: {e}")


if __name__ == "__main__":
    run_cli()
