from qdrant_client.models import GroupsResult


# How many retrieved chunks go into the prompt.
MAX_CHUNKS = 5

# Exact sentence the model must use when the context is not enough.
# check_answer() in cli.py looks for it, so keep the two in sync.
REFUSAL = "I could not find this movie in the provided sources."


SYSTEM_PROMPT_TEMPLATE = """You are a movie identification assistant. The user describes a movie they half-remember: a plot, a scene, or a small detail. Your task is to answer the question "Which movie is this?".

Rules:
- Use ONLY the numbered sources in the "Context" section below. Do not rely on your own knowledge of movies.
- Pick the source whose plot fragment best matches the user's description. The sources are ordered by search score, but the first one is not always the right answer.
- Cite the sources you used by their numbers in square brackets, for example [2]. Every claim must have a citation. Cite only numbers that exist in the Context.
- If several sources match, give the best one first and mention up to two alternatives, each with its citation.
- If the context is not enough to identify the movie with confidence, reply with exactly this sentence and nothing else: {refusal}
- Never invent a title that is not in the Context.
- Reply in the same language the user writes in (the refusal sentence stays as written).

Answer format:
Movie: <title> [<source number>]
Why it matches: <1-3 sentences that link the user's description to details from the plot fragment, with citations>

Context (numbered sources):
{{candidates}}
""".format(refusal=REFUSAL)


def build_system_prompt(answer_groups: GroupsResult, max_chunks: int = MAX_CHUNKS) -> str:
    """Format the top retrieved chunks as numbered sources: "[1] Title: plot"."""
    candidates = []
    for group in answer_groups.groups[:max_chunks]:
        payload = group.hits[0].payload or {}
        candidates.append({"movie_title": payload.get("title", "Unknown"), "plot": payload.get("plot", "")})

    return "\n\n".join(
        f"[{i}] {c['movie_title']}: {c['plot']}" for i, c in enumerate(candidates, start=1)
    )
