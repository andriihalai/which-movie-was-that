"""Evaluate the RAG system on the gold set.

Runs every query of tests/gold-set.jsonl through the same pipeline the CLI uses
(cli.run_rag: search -> prompt -> model -> citation check) and reports:

  * Recall@5 of the retriever: the expected movie (doc_id) is among the top-5 movies found
    (positive queries only); for multi_chunk queries also the share of needed chunks retrieved;
  * the share of answers with valid citations (Lab 4 contract) on positive queries:
    not a refusal, at least one citation, every cited number is a source of this request;
  * the share of correct refusals on negative queries: the answer is exactly REFUSAL.

Usage:
  python src/cli/evaluate.py                    # full run (needs Qdrant + embedding model + LLM)
  python src/cli/evaluate.py --retrieval-only   # Recall@5 only, no LLM calls
"""
import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import httpx
import ollama

from build_system_prompt import CHUNKS_PER_MOVIE, MAX_CHUNKS, REFUSAL, sources_from_groups
from cli import OLLAMA_MODEL, RagResult, run_rag
from search import COLLECTION, EMB_MODEL, search

ROOT = Path(__file__).resolve().parents[2]
GOLD_SET_PATH = ROOT / "tests" / "gold-set.jsonl"
CHUNKED_DATA_PATH = ROOT / "src" / "ingest" / "chunked_data.jsonl"
RESULTS_PATH = ROOT / "tests" / "gold-results.json"
TOP_K = MAX_CHUNKS  # Recall@5: the retriever is scored on exactly what goes into the prompt


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_chunk_index(path: Path) -> dict[str, int]:
    """uuid -> position of the chunk in its movie (duplicated chunks share a position)."""
    return {row["uuid"]: row["chunk_index_in_document"] for row in load_jsonl(path)}


def ordered_citations(answer: str) -> list[int]:
    """Cited source numbers in order of appearance: "Movie: X [2] ... [4]" -> [2, 4]."""
    return [int(n) for n in re.findall(r"\[(\d+)\]", answer)]


def chunk_coverage(item: dict, sources, chunk_index: dict[str, int]) -> float | None:
    """Share of the needed chunk positions that were retrieved for the expected movie."""
    needed = {chunk_index[u] for u in item["relevant_chunk_uuids"]}
    if not needed:
        return None
    found = {
        chunk_index[u]
        for s in sources if s.doc_id == item["expected_doc_id"]
        for u in s.chunk_uuids if u in chunk_index
    }
    return len(needed & found) / len(needed)


def evaluate_item(item: dict, chunk_index: dict[str, int], retrieval_only: bool) -> dict:
    if retrieval_only:
        groups = search(item["query"], top_k=TOP_K, group_size=CHUNKS_PER_MOVIE)
        result = RagResult(query=item["query"], sources=sources_from_groups(groups, TOP_K))
    else:
        result = run_rag(item["query"], top_k=TOP_K)

    retrieved = [s.doc_id for s in result.sources]
    expected = item["expected_doc_id"]
    rank = retrieved.index(expected) + 1 if expected in retrieved else None

    row = {
        "query_id": item["query_id"],
        "type": item["type"],
        "query": item["query"],
        "expected_title": item["expected_title"],
        "expected_doc_id": expected,
        "rank": rank,
        "retrieved": [{"title": s.title, "doc_id": s.doc_id, "chunk_uuids": s.chunk_uuids} for s in result.sources],
    }
    if item["type"] == "multi_chunk":
        row["chunk_coverage"] = chunk_coverage(item, result.sources, chunk_index)

    if retrieval_only:
        return row

    cited = ordered_citations(result.answer) if not result.refused and result.contract_ok else []
    first_cited_doc = (
        result.sources[cited[0] - 1].doc_id if cited and cited[0] <= len(result.sources) else None
    )
    row.update({
        "raw_answer": result.raw_answer,
        "answer": result.answer,
        "refused": result.refused,
        "contract_ok": result.contract_ok,
        "uncertain": not result.contract_ok,
        "citations": cited,
        # Lab 4 contract on an answer: it is not a refusal and its citations are valid.
        "valid_citations": result.contract_ok and not result.refused,
        # The main answer ("Movie: <title> [k]") points to the expected movie.
        "correct_source": expected is not None and first_cited_doc == expected,
    })
    return row


def share(rows: list[dict], predicate) -> float | None:
    return round(sum(1 for r in rows if predicate(r)) / len(rows), 4) if rows else None


def compute_metrics(rows: list[dict], retrieval_only: bool) -> dict:
    ok_rows = [r for r in rows if "error" not in r]
    positive = [r for r in ok_rows if r["type"] != "negative"]
    negative = [r for r in ok_rows if r["type"] == "negative"]
    multi = [r for r in positive if r["type"] == "multi_chunk"]

    metrics = {
        "recall@1": share(positive, lambda r: r["rank"] == 1),
        f"recall@{TOP_K}": share(positive, lambda r: r["rank"] is not None),
        f"recall@{TOP_K}_by_type": {
            t: share([r for r in positive if r["type"] == t], lambda r: r["rank"] is not None)
            for t in ("single", "multi_chunk")
        },
        "multi_chunk_coverage": (
            round(sum(r["chunk_coverage"] for r in multi) / len(multi), 4) if multi else None
        ),
    }
    if not retrieval_only:
        metrics.update({
            "valid_citation_rate": share(positive, lambda r: r["valid_citations"]),
            "correct_source_rate": share(positive, lambda r: r["correct_source"]),
            "false_refusal_rate": share(positive, lambda r: r["refused"]),
            "uncertain_rate": share(ok_rows, lambda r: r["uncertain"]),
            "correct_refusal_rate": share(negative, lambda r: r["refused"]),
        })
    metrics["counts"] = {
        "total": len(rows),
        "positive": len(positive),
        "negative": len(negative),
        "multi_chunk": len(multi),
        "errors": len(rows) - len(ok_rows),
    }
    return metrics


def status(row: dict, retrieval_only: bool) -> str:
    if "error" in row:
        return "ERROR"
    if retrieval_only:
        return ""
    if row["type"] == "negative":
        return "refused (ok)" if row["refused"] else ("UNCERTAIN" if row["uncertain"] else "ANSWERED (bad)")
    if row["refused"]:
        return "refused (bad)"
    if row["uncertain"]:
        return "UNCERTAIN"
    return "cited ok, " + ("right movie" if row["correct_source"] else "WRONG movie")


def print_metrics(metrics: dict) -> None:
    print("\n" + "=" * 70)
    for name, value in metrics.items():
        if isinstance(value, dict):
            print(f"{name}:")
            for k, v in value.items():
                print(f"    {k:<20}{v}")
        else:
            print(f"{name:<24}{value}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", type=Path, default=GOLD_SET_PATH)
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    parser.add_argument("--retrieval-only", action="store_true", help="only Recall@5, do not call the LLM")
    args = parser.parse_args()

    gold = load_jsonl(args.gold)
    chunk_index = load_chunk_index(CHUNKED_DATA_PATH)
    mode = "retrieval only" if args.retrieval_only else f"full RAG, model {OLLAMA_MODEL}"
    print(f"Running {len(gold)} queries ({mode}, top-{TOP_K}, {CHUNKS_PER_MOVIE} chunks per movie)...\n")
    print(f"{'ID':<5}{'TYPE':<13}{'RANK':<6}{'TITLE':<28}STATUS")
    print("-" * 70)

    rows = []
    started = time.time()
    for item in gold:
        try:
            row = evaluate_item(item, chunk_index, args.retrieval_only)
        except (ollama.ResponseError, httpx.HTTPError, ConnectionError) as e:
            row = {"query_id": item["query_id"], "type": item["type"], "query": item["query"], "error": str(e)}
        rows.append(row)

        rank = "-" if item["type"] == "negative" else str(row.get("rank") or "miss")
        title = (item["expected_title"] or "(none)")[:26]
        print(f"{item['query_id']:<5}{item['type']:<13}{rank:<6}{title:<28}{status(row, args.retrieval_only)}")

    metrics = compute_metrics(rows, args.retrieval_only)
    print_metrics(metrics)

    config = {
        "mode": "retrieval_only" if args.retrieval_only else "full",
        "collection": COLLECTION,
        "embedder": EMB_MODEL,
        "retrieval": "hybrid dense + bm25, RRF, grouped by doc_id",
        "llm": None if args.retrieval_only else OLLAMA_MODEL,
        "top_k": TOP_K,
        "chunks_per_movie": CHUNKS_PER_MOVIE,
        "refusal": REFUSAL,
        "gold_set": str(args.gold.relative_to(ROOT)) if args.gold.is_relative_to(ROOT) else str(args.gold),
        "seconds": round(time.time() - started, 1),
    }
    args.out.write_text(
        json.dumps({"metrics": metrics, "config": config, "per_query": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()
