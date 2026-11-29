"""Retrieval over the medical Chroma collection (contract C4).

Three modes: "dense" (BGE-M3 + Chroma), "hybrid" (BM25 + dense, fused by
reciprocal rank fusion), and "hybrid_rerank" (hybrid top-20 reranked by the
cross-encoder BAAI/bge-reranker-v2-m3). The embedding model, the Chroma
collection, the BM25 index and the reranker are each loaded once (first
call) and cached, so repeated calls to ``retrieve`` stay fast.

Score semantics differ by mode -- the same distinction ``pipeline.py`` already
documents in ``_dense_top1_score()``: for "dense", ``score`` is a Chroma
cosine similarity (1 - distance), exactly as C4 specifies. For "hybrid",
``score`` is the reciprocal-rank-fusion score instead -- it is NOT a cosine
similarity, and is only used to pick the final top-k, not for the refusal
gate. The gate always uses the dense top-1 cosine similarity, fetched
separately when needed (``pipeline.py`` already does this; nothing changes
there).
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

import config


@lru_cache(maxsize=1)
def get_embedder() -> Any:
    """Load BGE-M3 once: fp16 on CUDA when available, float32 on CPU."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(config.EMBED_MODEL, device=device)
    if device == "cuda":
        model = model.half()
    return model


def get_client() -> Any:
    """Open the persistent Chroma client on the configured directory (telemetry off)."""
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(config.CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )


def collection_exists(client: Any, name: str) -> bool:
    """Return True if a collection called ``name`` exists in this Chroma database."""
    names = [getattr(item, "name", item) for item in client.list_collections()]
    return name in names


@lru_cache(maxsize=1)
def get_collection() -> Any:
    """Return the cached "medical" collection; fail clearly if it was never built.

    Only the "missing collection" case gets the friendly message: any other
    Chroma error (locked or corrupt database) is allowed to surface unchanged.
    """
    client = get_client()
    if not collection_exists(client, config.COLLECTION):
        raise RuntimeError(
            f"Chroma collection '{config.COLLECTION}' not found in {config.CHROMA_DIR}. "
            "Run: python src/index.py --rebuild"
        )
    return client.get_collection(config.COLLECTION)


def embed_query(query: str) -> list[float]:
    """Embed one query with the same model and normalisation used for the chunks."""
    vector = get_embedder().encode([query], normalize_embeddings=True)[0]
    return vector.astype("float32").tolist()


def dense_search(query: str, n: int) -> list[dict[str, Any]]:
    """Return the ``n`` most similar chunks, each with its cosine similarity as ``score``."""
    collection = get_collection()
    n = min(n, collection.count())
    if n <= 0:
        return []
    result = collection.query(
        query_embeddings=[embed_query(query)],
        n_results=n,
        include=["documents", "metadatas", "distances"],
    )
    hits: list[dict[str, Any]] = []
    for chunk_id, text, meta, distance in zip(
        result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        hits.append(
            {
                "chunk_id": chunk_id,
                "source": meta["source"],
                "page": int(meta["page"]),
                "section": meta.get("section") or None,
                "text": text,
                "score": 1.0 - float(distance),
            }
        )
    return hits


# --------------------------------------------------------------------------- #
# BM25 (sparse / lexical retrieval, used by "hybrid")
# --------------------------------------------------------------------------- #
_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase word tokenizer for BM25. Simple on purpose: BM25 only needs
    consistent tokens, not the BGE-M3 tokenizer used for chunk sizing (C2)."""
    return _TOKEN.findall(text.lower())


@lru_cache(maxsize=1)
def get_bm25_index() -> tuple[Any, list[dict[str, Any]]]:
    """Build (once) and cache a BM25 index over every chunk in chunks.jsonl.

    Returns (bm25_index, chunk_records) where chunk_records[i] corresponds to
    the i-th document indexed by BM25 (same order). Loaded from
    05_DATASETS/processed/chunks.jsonl -- the exact corpus the dense index
    was built from (C2). Raises clearly if that file is missing, mirroring
    get_collection()'s "run the build step first" message.
    """
    chunks_path = config.PROCESSED_DIR / "chunks.jsonl"
    if not chunks_path.exists():
        raise RuntimeError(
            f"chunks.jsonl not found at {chunks_path}. Run: python src/ingest.py"
        )
    records: list[dict[str, Any]] = []
    with open(chunks_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise RuntimeError(f"{chunks_path} is empty.")
    tokenized = [_tokenize(record["text"]) for record in records]
    return BM25Okapi(tokenized), records


def bm25_search(query: str, n: int) -> list[dict[str, Any]]:
    """Return the top-``n`` chunks by BM25 score, in the C4 dict shape.

    ``score`` here is the raw BM25 score (unbounded, not a cosine similarity).
    It is only used internally by reciprocal rank fusion (by rank, not by
    this value) -- it never reaches the final hybrid output or the gate.
    """
    bm25, records = get_bm25_index()
    n = min(n, len(records))
    if n <= 0:
        return []
    scores = bm25.get_scores(_tokenize(query))
    ranked_indices = sorted(range(len(records)), key=lambda i: scores[i], reverse=True)[:n]
    hits: list[dict[str, Any]] = []
    for i in ranked_indices:
        record = records[i]
        hits.append(
            {
                "chunk_id": record["chunk_id"],
                "source": record["source"],
                "page": int(record["page"]),
                "section": record.get("section") or None,
                "text": record["text"],
                "score": float(scores[i]),
            }
        )
    return hits


# --------------------------------------------------------------------------- #
# Reciprocal rank fusion (combines dense and BM25 rankings for "hybrid")
# --------------------------------------------------------------------------- #
RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]], rrf_k: int = RRF_K
) -> list[dict[str, Any]]:
    """Fuse several ranked chunk lists into one, by chunk_id, using RRF.

    score(chunk) = sum over every list containing it of 1 / (rrf_k + rank),
    rank starting at 1. A chunk present in only one list still gets a
    (smaller) score from that list alone. The chunk's displayed fields
    (text/source/page/section) come from the first list it is found in --
    dense is passed first by hybrid_search(), so dense metadata wins ties.
    Returns chunks sorted by fused score, each with ``score`` replaced by
    the fusion score (see module docstring: NOT a cosine similarity).
    """
    fused_scores: dict[str, float] = {}
    chunk_by_id: dict[str, dict[str, Any]] = {}
    for ranked_list in ranked_lists:
        for rank, chunk in enumerate(ranked_list, start=1):
            chunk_id = chunk["chunk_id"]
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunk_by_id.setdefault(chunk_id, chunk)

    ordered_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)
    fused: list[dict[str, Any]] = []
    for chunk_id in ordered_ids:
        chunk = dict(chunk_by_id[chunk_id])
        chunk["score"] = fused_scores[chunk_id]
        fused.append(chunk)
    return fused


def hybrid_search(query: str, k: int) -> list[dict[str, Any]]:
    """BM25 top-20 + dense top-20, fused by RRF (k=60), keep the final top-``k``.

    The "top-20 each, keep top-5" numbers are fixed by the team orders (C2),
    independent of the requested ``k`` for the final cut -- only the final
    slice size follows ``k``.
    """
    FUSION_POOL = 20
    dense_hits = dense_search(query, FUSION_POOL)
    bm25_hits = bm25_search(query, FUSION_POOL)
    fused = reciprocal_rank_fusion([dense_hits, bm25_hits])
    return fused[:k]


# --------------------------------------------------------------------------- #
# Cross-encoder reranking (used by "hybrid_rerank")
# --------------------------------------------------------------------------- #
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


@lru_cache(maxsize=1)
def get_reranker() -> Any:
    """Load the cross-encoder once: fp16 on CUDA when available, float32 on CPU.

    Same precision rule as get_embedder() (BGE-M3): fp16 is safe for this
    model on CUDA for inference-only reranking.
    """
    import torch
    from sentence_transformers import CrossEncoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrossEncoder(RERANK_MODEL, device=device)
    if device == "cuda":
        model.model = model.model.half()
    return model


def rerank(query: str, chunks: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """Rerank ``chunks`` for ``query`` with the cross-encoder, keep the top-``k``.

    Replaces each chunk's ``score`` with the reranker's relevance score (not a
    cosine similarity either -- same rule as hybrid's RRF score, see module
    docstring). Order in, order out is irrelevant: the cross-encoder scores
    every (query, chunk) pair fresh and resorts.
    """
    if not chunks:
        return []
    reranker = get_reranker()
    pairs = [(query, chunk["text"]) for chunk in chunks]
    scores = reranker.predict(pairs)
    reranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)
    result: list[dict[str, Any]] = []
    for chunk, score in reranked[:k]:
        new_chunk = dict(chunk)
        new_chunk["score"] = float(score)
        result.append(new_chunk)
    return result


def hybrid_rerank_search(query: str, k: int) -> list[dict[str, Any]]:
    """Hybrid top-20, reranked by the cross-encoder, keep the final top-``k``."""
    RERANK_POOL = 20
    hybrid_top20 = hybrid_search(query, RERANK_POOL)
    return rerank(query, hybrid_top20, k)


def retrieve(query: str, k: int = config.TOP_K, mode: str = "dense") -> list[dict[str, Any]]:
    """Retrieve the top-``k`` chunks for ``query`` (contract C4).

    Each dict has exactly: chunk_id, source, page, section, text, score.
    """
    if not query or not query.strip():
        raise ValueError("The query is empty.")
    if mode == "dense":
        return dense_search(query, k)
    if mode == "hybrid":
        return hybrid_search(query, k)
    if mode == "hybrid_rerank":
        return hybrid_rerank_search(query, k)
    raise ValueError(f"Unknown retrieval mode: {mode!r}")