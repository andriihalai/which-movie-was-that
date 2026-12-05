import os
import re
from dataclasses import dataclass, field

import httpx
import ollama
from dotenv import load_dotenv

from build_system_prompt import (
    CHUNKS_PER_MOVIE,
    MAX_CHUNKS,
    REFUSAL,
    SYSTEM_PROMPT_TEMPLATE,
    Source,
    format_sources,
    sources_from_groups,
)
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
    # num_ctx: several chunks per movie make the prompt longer than ollama's default context.
    response = llm.chat(
        model=OLLAMA_MODEL, messages=messages, think=False, options={"temperature": 0, "num_ctx": 8192}
    )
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


@dataclass
class RagResult:
    """Everything one request went through: used by the CLI (answer) and by evaluation (the rest)."""
    query: str
    sources: list[Source] = field(default_factory=list)
    raw_answer: str = ""   # model output before the contract check ("" if the model was not called)
    contract_ok: bool = True
    answer: str = ""       # what the user sees: model answer, REFUSAL or UNCERTAIN

    @property
    def refused(self) -> bool:
        return self.answer == REFUSAL


def run_rag(user_query: str, top_k: int = MAX_CHUNKS) -> RagResult:
    """Retrieve -> build prompt -> call model -> check citations (UNCERTAIN if they don't match)."""
    results = search(user_query, top_k=top_k, group_size=CHUNKS_PER_MOVIE)
    sources = sources_from_groups(results, MAX_CHUNKS)
    if not sources:
        return RagResult(query=user_query, answer=REFUSAL)

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(candidates=format_sources(sources))
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
    ]

    raw = ask_model(messages)
    ok, answer = check_answer(raw, set(range(1, len(sources) + 1)))
    return RagResult(
        query=user_query,
        sources=sources,
        raw_answer=raw,
        contract_ok=ok,
        answer=answer if ok else UNCERTAIN,
    )


def answer_query(user_query: str, top_k: int = MAX_CHUNKS) -> str:
    return run_rag(user_query, top_k).answer


def format_found_movies(sources: list[Source]) -> str:
    """The movies the model saw, numbered as in its citations: "[1] Title (2 chunks)"."""
    if not sources:
        return "\nSources: nothing found."
    lines = [f"  [{i}] {s.title} ({len(s.chunk_uuids)} chunk{'s' if len(s.chunk_uuids) != 1 else ''})"
             for i, s in enumerate(sources, start=1)]
    return "\nSources:\n" + "\n".join(lines)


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
            result = run_rag(user_query)
            print(result.answer)
            print(format_found_movies(result.sources))
        except (ollama.ResponseError, httpx.HTTPError, ConnectionError) as e:
            print(f"Model error: {e}")


if __name__ == "__main__":
    run_cli()
