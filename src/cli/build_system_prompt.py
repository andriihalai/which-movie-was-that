from qdrant_client.models import GroupsResult


SYSTEM_PROMPT_TEMPLATE = """You are a movie identification assistant. The user describes a movie they half-remember: a plot, a scene, or a small detail. Your task is to answer the question "Which movie is this?".

Rules:
- Use ONLY the candidate movies listed in the "Context" section below. Do not rely on your own knowledge of movies.
- Pick the candidate whose plot fragment best matches the user's description. The candidates are ordered by search score, but the first one is not always the right answer.
- If several candidates match, give the best one first and mention up to two alternatives.
- If no candidate matches the description, say honestly that you could not find the movie. Do not invent a title.
- Reply in the same language the user writes in.

Answer format:
Movie: <title>
Why it matches: <1-3 sentences that link the user's description to details from the plot fragment>

Context (candidate movies with plot fragments):
{candidates}
"""


def build_system_prompt(answer_groups: GroupsResult):
    candidates = []
    for group in answer_groups.groups:
        hit = group.hits[0]
        candidates.append({"movie_title": hit.payload["title"], "plot": hit.payload["plot"]})

    candidates_formatted = "\n".join(
        f"{i}. {c['movie_title']}: {c['plot']}" for i, c in enumerate(candidates, start=1)
    )
    
    return candidates_formatted


