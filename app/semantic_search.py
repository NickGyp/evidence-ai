import numpy as np

from app.database import get_embeddings_for_search
from app.embeddings import MODEL_NAME, embed_text


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    vector_a = np.asarray(vector_a, dtype=np.float32)
    vector_b = np.asarray(vector_b, dtype=np.float32)

    if vector_a.ndim != 1 or vector_b.ndim != 1:
        raise ValueError("Vectors must be one-dimensional")

    if vector_a.shape != vector_b.shape or vector_a.size == 0:
        raise ValueError("Vectors must have the same non-zero dimensions")

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Cannot calculate similarity for zero vectors")

    similarity = np.dot(vector_a, vector_b) / (norm_a * norm_b)

    return float(similarity)


def semantic_search(query: str, top_k: int = 5, db_path=None):
    if not query.strip():
        raise ValueError("Query cannot be empty")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    stored_embeddings = get_embeddings_for_search(MODEL_NAME, db_path)

    if not stored_embeddings:
        return []

    query_vector = embed_text(query)
    results = []

    for item in stored_embeddings:
        chunk_vector = np.frombuffer(
            item["vector"],
            dtype=np.float32
        )

        if chunk_vector.size != item["dimensions"]:
            raise ValueError("Stored embedding dimensions do not match")

        score = cosine_similarity(query_vector, chunk_vector)

        results.append({
            "chunk_id": item["chunk_id"],
            "document_id": item["document_id"],
            "filename": item["filename"],
            "page": item["page"],
            "text": item["text"],
            "score": score
        })

    results.sort(key=lambda result: result["score"], reverse=True)

    return results[:top_k]