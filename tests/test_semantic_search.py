import numpy as np

from app.semantic_search import cosine_similarity
from app.semantic_search import semantic_search


def test_cosine_similarity():
    vector_a = np.array([1.0, 0.0], dtype=np.float32)
    vector_b = np.array([1.0, 0.0], dtype=np.float32)
    vector_c = np.array([0.0, 1.0], dtype=np.float32)
    vector_d = np.array([-1.0, 0.0], dtype=np.float32)

    assert np.isclose(cosine_similarity(vector_a, vector_b), 1.0)
    assert np.isclose(cosine_similarity(vector_a, vector_c), 0.0)
    assert np.isclose(cosine_similarity(vector_a, vector_d), -1.0)


def test_semantic_search_ranking(tmp_path, monkeypatch):
    from app.database import (
        init_db,
        save_document,
        get_document_chunks,
        save_chunk_embedding,
    )
    from app.embeddings import MODEL_NAME

    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "AI research."}]

    chunks = [
        {"filename": "test.pdf", "page": 1, "text": "Artificial intelligence."},
        {"filename": "test.pdf", "page": 1, "text": "Football match."}
    ]

    document_id = save_document("test.pdf", pages, chunks, test_db)
    stored_chunks = get_document_chunks(document_id, test_db)

    save_chunk_embedding(
        stored_chunks[0]["id"],
        MODEL_NAME,
        np.array([1.0, 0.0], dtype=np.float32),
        test_db
    )

    save_chunk_embedding(
        stored_chunks[1]["id"],
        MODEL_NAME,
        np.array([0.0, 1.0], dtype=np.float32),
        test_db
    )

    monkeypatch.setattr(
        "app.semantic_search.embed_text",
        lambda query: np.array([1.0, 0.0], dtype=np.float32)
    )

    results = semantic_search("AI", top_k=2, db_path=test_db)

    assert len(results) == 2
    assert results[0]["text"] == "Artificial intelligence."
    assert results[1]["text"] == "Football match."
    assert results[0]["score"] > results[1]["score"]