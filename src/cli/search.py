from qdrant_client import QdrantClient, models
from qdrant_client.models import GroupsResult
from dotenv import load_dotenv
import os
import ollama


load_dotenv()


COLLECTION = "movies_new"
DENSE_MODEL = "intfloat/multilingual-e5-small"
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


def search(query: str, top_k: int = 10, k: int = 60, weights: list[float] = [1.0, 2.0]):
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
        group_size=1,
        limit=top_k,
    )
    
    return res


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
    res = search("a man cannot form new memories and uses photos and tattoos to track down his wife's killer", top_k=5, k=60, weights=[1.0, 2.0])
    print(build_system_prompt(res))
    