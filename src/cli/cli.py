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


# Shown when the model's citations don't match the sources found for this request.
UNCERTAIN = "I'm not sure about the answer: the model could not back it up with the found sources."


def ask_model(messages: list[dict]) -> str:
    """Send the chat to the model through the ollama library and return the answer text."""
    response = llm.chat(model=OLLAMA_MODEL, messages=messages, think=False, options={"temperature": 0})
    return response.message.content or ""


def parse_citations(answer: str) -> set[int]:
    """Extract cited source ids from the answer: "Memento [2], see also [4]" -> {2, 4}."""
    return {int(n) for n in re.findall(r"\[(\d+)\]", answer)}


def check_answer(answer: str, valid_ids: set[int]) -> tuple[bool, str]:
    """Contract between the model and the app.

    Returns (ok, cleaned answer). The answer is ok if it is the refusal sentence,
    or if it cites at least one source and every cited id is one of the chunks
    retrieved for this request.
    """
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
    if REFUSAL in answer:
        return True, REFUSAL

    cited = parse_citations(answer)
    return bool(cited) and cited <= valid_ids, answer


def answer_query(user_query: str, top_k: int = MAX_CHUNKS) -> str:
    """Retrieve -> build prompt -> call model -> check citations (UNCERTAIN if they don't match)."""
    results = search(user_query, top_k=top_k)
    valid_ids = set(range(1, min(len(results.groups), MAX_CHUNKS) + 1))
    if not valid_ids:
        return REFUSAL

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(candidates=build_system_prompt(results))
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
    ]

    ok, answer = check_answer(ask_model(messages), valid_ids)
    return answer if ok else UNCERTAIN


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
