from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load models once (cached)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
reranker_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')


def bm25_retrieval(query, chunks, top_k=10):
    """Keyword-based retrieval using BM25"""
    tokenized_chunks = [chunk.lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    scores = bm25.get_scores(query.lower().split())

    top_indices = np.argsort(scores)[-top_k:][::-1]

    results = []
    for idx in top_indices:
        results.append({
            "chunk": chunks[idx],
            "score": float(scores[idx]),
            "index": int(idx)
        })

    return results


def semantic_retrieval(query, chunks, top_k=10):
    """Embedding-based semantic retrieval"""
    query_embedding = embedding_model.encode([query])
    chunk_embeddings = embedding_model.encode(chunks)

    similarities = cosine_similarity(query_embedding, chunk_embeddings)[0]
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    results = []
    for idx in top_indices:
        results.append({
            "chunk": chunks[idx],
            "score": float(similarities[idx]),
            "index": int(idx)
        })

    return results


def hybrid_retrieval(query, chunks, top_k=10, alpha=0.5):
    """
    Combine BM25 and semantic search
    alpha=0.5 means equal weight
    alpha=0.7 means more weight to semantic
    alpha=0.3 means more weight to keywords
    """
    # Get BM25 scores
    tokenized_chunks = [chunk.lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    bm25_scores = bm25.get_scores(query.lower().split())

    # Get semantic scores
    query_embedding = embedding_model.encode([query])
    chunk_embeddings = embedding_model.encode(chunks)
    semantic_scores = cosine_similarity(query_embedding, chunk_embeddings)[0]

    # Normalize both scores to 0-1 range
    bm25_norm = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-10)
    semantic_norm = (semantic_scores - semantic_scores.min()) / (semantic_scores.max() - semantic_scores.min() + 1e-10)

    # Combine with weighted average
    hybrid_scores = alpha * semantic_norm + (1 - alpha) * bm25_norm

    # Get top results
    top_indices = np.argsort(hybrid_scores)[-top_k:][::-1]

    results = []
    for idx in top_indices:
        results.append({
            "chunk": chunks[idx],
            "hybrid_score": float(hybrid_scores[idx]),
            "bm25_score": float(bm25_norm[idx]),
            "semantic_score": float(semantic_norm[idx]),
            "index": int(idx)
        })

    return results


def rerank_results(query, retrieved_results, top_k=3):
    """
    Rerank retrieved chunks using cross-encoder
    Cross-encoder is slower but more accurate than bi-encoder
    """
    chunks = [r["chunk"] for r in retrieved_results]

    # Create query-chunk pairs
    pairs = [[query, chunk] for chunk in chunks]

    # Get reranking scores
    rerank_scores = reranker_model.predict(pairs)

    # Sort by rerank score
    for i, result in enumerate(retrieved_results):
        result["rerank_score"] = float(rerank_scores[i])

    # Sort and return top_k
    reranked = sorted(retrieved_results, key=lambda x: x["rerank_score"], reverse=True)

    return reranked[:top_k]


def advanced_retrieval_pipeline(query, chunks, top_k=3, method="hybrid_rerank"):
    """
    Complete retrieval pipeline with multiple strategies

    Methods:
    - "basic": Simple semantic search (your original)
    - "bm25": Keyword-based only
    - "semantic": Embedding-based only
    - "hybrid": BM25 + semantic combined
    - "hybrid_rerank": Hybrid + cross-encoder reranking (BEST)
    """

    if method == "basic" or method == "semantic":
        results = semantic_retrieval(query, chunks, top_k=top_k)

    elif method == "bm25":
        results = bm25_retrieval(query, chunks, top_k=top_k)

    elif method == "hybrid":
        results = hybrid_retrieval(query, chunks, top_k=top_k, alpha=0.6)

    elif method == "hybrid_rerank":
        # Step 1: Hybrid retrieval (get top 10 candidates)
        candidates = hybrid_retrieval(query, chunks, top_k=10, alpha=0.6)

        # Step 2: Rerank top 10 to get final top 3
        results = rerank_results(query, candidates, top_k=top_k)

    else:
        raise ValueError(f"Unknown method: {method}")

    return results


def compare_retrieval_methods(query, chunks, top_k=3):
    """
    Compare all retrieval methods side-by-side
    Useful for debugging and showing improvement
    """
    methods = ["basic", "bm25", "hybrid", "hybrid_rerank"]

    comparison = {}
    for method in methods:
        comparison[method] = advanced_retrieval_pipeline(query, chunks, top_k, method)

    return comparison