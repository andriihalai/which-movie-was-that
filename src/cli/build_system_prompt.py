from dataclasses import dataclass

from qdrant_client.models import GroupsResult


# How many retrieved movies (numbered sources) go into the prompt.
MAX_CHUNKS = 5

# How many best chunks of one movie are merged into its source.
# Lets the model answer questions that need details from several parts of a plot.
CHUNKS_PER_MOVIE = 2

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


@dataclass
class Source:
    """One numbered source in the prompt: a movie and the plot chunks retrieved for it."""
    doc_id: str
    title: str
    chunk_uuids: list[str]
    plot: str


def sources_from_groups(answer_groups: GroupsResult, max_chunks: int = MAX_CHUNKS) -> list[Source]:
    """Turn search groups into sources; source i+1 in the prompt is sources[i].

    Chunks of one movie keep the search order (best first). Duplicate chunk texts
    (the dataset has some) are merged so the model does not read the same text twice.
    """
    sources = []
    for group in answer_groups.groups[:max_chunks]:
        texts, uuids = [], []
        for hit in group.hits:
            payload = hit.payload or {}
            uuids.append(str(hit.id))
            text = payload.get("plot", "")
            if text and text not in texts:
                texts.append(text)
        first = group.hits[0].payload or {}
        sources.append(Source(
            doc_id=str(group.id),
            title=first.get("title", "Unknown"),
            chunk_uuids=uuids,
            plot=" ... ".join(texts),
        ))
    return sources


def build_system_prompt(answer_groups: GroupsResult, max_chunks: int = MAX_CHUNKS) -> str:
    """Format the top retrieved movies as numbered sources: "[1] Title: plot"."""
    return format_sources(sources_from_groups(answer_groups, max_chunks))


def format_sources(sources: list[Source]) -> str:
    return "\n\n".join(f"[{i}] {s.title}: {s.plot}" for i, s in enumerate(sources, start=1))
