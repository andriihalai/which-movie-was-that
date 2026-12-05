from qdrant_client import QdrantClient, models
from qdrant_client.models import GroupsResult
from dotenv import load_dotenv
import os
import ollama


load_dotenv()


COLLECTION = "movies_new"
BM25_MODEL = "qdrant/bm25"


client = QdrantClient(
    url="https://3e7860e6-72ed-4a5a-b129-6dd85add6c70.eu-central-1-0.aws.cloud.qdrant.io",
    api_key=os.getenv("QDRANT_API_KEY"),
    cloud_inference=True,
    timeout=60,
)


EMB_MODEL = "qwen3-embedding:0.6b"
QUERY_PREFIX = "Instruct: Given a description of a movie plot, retrieve the matching movie\nQuery: "

def embed_query(query: str) -> list[float]:
    return ollama.embed(model=EMB_MODEL, input=[QUERY_PREFIX + query])["embeddings"][0]


def search(query: str, top_k: int = 10, k: int = 60, weights: list[float] = [1.0, 1.0], group_size: int = 1):
    """Hybrid (dense + BM25, fused with RRF) search, grouped by movie.

    Returns up to top_k movies; each group holds up to group_size best chunks of that movie.
    """
    qvec = embed_query(query)
    res = client.query_points_groups(
        COLLECTION,
        prefetch=[
            models.Prefetch(
                query=qvec,
                using="dense",
                limit=100,
            ),
            models.Prefetch(
                query=models.Document(text=query, model=BM25_MODEL),
                using="bm25",
                limit=100,
            ),
        ],
        query=models.RrfQuery(rrf=models.Rrf(k=k, weights=weights)),
        group_by="doc_id",
        group_size=group_size,
        limit=top_k,
    )

    return res


def search_dense(query: str, top_k: int = 10):
    qvec = embed_query(query)
    res = client.query_points_groups(
        COLLECTION,
        query=qvec,
        using="dense",
        group_by="doc_id",
        group_size=1,
        limit=top_k,
        with_payload=True,
    )
    return [g.hits[0] for g in res.groups]


def search_bm25(query: str, top_k: int = 10):
    res = client.query_points_groups(
        COLLECTION,
        query=models.Document(text=query, model=BM25_MODEL),
        using="bm25",
        group_by="doc_id",
        group_size=1,
        limit=top_k,
        with_payload=True,
    )
    return [g.hits[0] for g in res.groups]


def build_system_prompt(answer_groups: GroupsResult):
    candidates = []
    for group in answer_groups.groups:
        hit = group.hits[0]
        candidates.append({"movie_title": hit.payload["title"], "plot": hit.payload["plot"]})

    candidates_formatted = "\n".join(
        f"{i}. {c['movie_title']}: {c['plot']}" for i, c in enumerate(candidates, start=1)
    )
    
    return candidates_formatted


if __name__ == "__main__":
    query = "people go to other people's dreams and change their minds or steal secrets"
    
    res_dense = search_dense(query, top_k=5)
    print("Dense search results:")
    for i, hit in enumerate(res_dense, start=1):
        print(f"{i}. {hit.payload['title']}. Score: {hit.score:.4f}")
        
    res_bm25 = search_bm25(query, top_k=5)
    print("\nBM25 search results:")
    for i, hit in enumerate(res_bm25, start=1):
        print(f"{i}. {hit.payload['title']}. Score: {hit.score:.4f}")
    res = search(query, top_k=5, k=60, weights=[1.0, 1.0])
    print("\nRRF search results:")
    for i, group in enumerate(res.groups, start=1):
        hit = group.hits[0]
        print(f"{i}. {hit.payload['title']}. Score: {hit.score:.4f}")
    # print(build_system_prompt(res))
