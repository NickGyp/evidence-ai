import numpy as np
import pytest
from app.database import (
    get_document_chunks,
    get_chunk_embedding,
    get_document,
    init_db,
    save_document,
    update_document_embedding_status,
    claim_document_for_embedding,
    finish_document_embedding,
)

from app.document_embeddings import embed_document
from app.embeddings import MODEL_NAME
from app.document_embeddings import retry_stale_document
from app.database import get_connection
from contextlib import closing

def test_embed_document(tmp_path, monkeypatch):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [
        {"page": 1, "text": "Artificial intelligence in healthcare."},
        {"page": 2, "text": "Machine learning supports research."}
    ]

    chunks = [
        {"filename": "test.pdf", "page": 1, "text": pages[0]["text"]},
        {"filename": "test.pdf", "page": 2, "text": pages[1]["text"]}
    ]

    document_id = save_document("test.pdf", pages, chunks, test_db)

    def fake_embed_texts(texts):
        assert texts == [chunk["text"] for chunk in chunks]

        return np.array([
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6]
        ], dtype=np.float32)

    monkeypatch.setattr(
        "app.document_embeddings.embed_texts",
        fake_embed_texts
    )

    count = embed_document(document_id, test_db)

    assert count == 2

    stored_chunks = get_document_chunks(document_id, test_db)

    expected_vectors = [
        np.array([0.1, 0.2, 0.3], dtype=np.float32),
        np.array([0.4, 0.5, 0.6], dtype=np.float32)
    ]

    for chunk, expected_vector in zip(stored_chunks, expected_vectors):
        restored_vector = get_chunk_embedding(
            chunk["id"],
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            test_db
        )

        np.testing.assert_array_equal(restored_vector, expected_vector)


def test_embed_document_wrong_vector_count(tmp_path, monkeypatch):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "First chunk. Second chunk."}]

    chunks = [
        {"filename": "test.pdf", "page": 1, "text": "First chunk."},
        {"filename": "test.pdf", "page": 1, "text": "Second chunk."}
    ]

    document_id = save_document("test.pdf", pages, chunks, test_db)

    def fake_embed_texts(texts):
        return np.array([[0.1, 0.2, 0.3]], dtype=np.float32)

    monkeypatch.setattr(
        "app.document_embeddings.embed_texts",
        fake_embed_texts
    )

    with pytest.raises(
        ValueError,
        match="Number of embeddings does not match number of chunks"
    ):
        embed_document(document_id, test_db)

    stored_chunks = get_document_chunks(document_id, test_db)

    for chunk in stored_chunks:
        assert get_chunk_embedding(
            chunk["id"],
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            test_db
        ) is None


def test_embed_document_updates_status_to_ready(tmp_path, monkeypatch):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "AI in healthcare."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "AI in healthcare."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_db)

    assert get_document(document_id, test_db)["embedding_status"] == "pending"

    def fake_embed_texts(texts):
        assert texts == ["AI in healthcare."]

        assert get_document(
            document_id, test_db
        )["embedding_status"] == "processing"

        return np.array([[0.1, 0.2, 0.3]], dtype=np.float32)

    monkeypatch.setattr(
        "app.document_embeddings.embed_texts",
        fake_embed_texts
    )

    count = embed_document(document_id, test_db)

    assert count == 1
    assert get_document(document_id, test_db)["embedding_status"] == "ready"


def test_embed_document_updates_status_to_failed(tmp_path, monkeypatch):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "AI in healthcare."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "AI in healthcare."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_db)

    def fake_embed_texts(texts):
        assert get_document(document_id, test_db)["embedding_status"] == "processing"
        raise RuntimeError("Embedding model failed")

    monkeypatch.setattr(
        "app.document_embeddings.embed_texts",
        fake_embed_texts
    )

    with pytest.raises(RuntimeError, match="Embedding model failed"):
        embed_document(document_id, test_db)

    assert get_document(document_id, test_db)["embedding_status"] == "failed"

    stored_chunks = get_document_chunks(document_id, test_db)

    for chunk in stored_chunks:
        assert get_chunk_embedding(
            chunk["id"],
            MODEL_NAME,
            test_db
        ) is None


def test_embed_document_skips_ready_document(tmp_path, monkeypatch):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "AI in healthcare."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "AI in healthcare."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_db)

    update_document_embedding_status(
        document_id, "ready", test_db
    )

    def fake_embed_texts(texts):
        raise AssertionError("Embedding model should not be called")

    monkeypatch.setattr(
        "app.document_embeddings.embed_texts",
        fake_embed_texts
    )

    result = embed_document(document_id, test_db)

    assert result == 0
    assert get_document(document_id, test_db)["embedding_status"] == "ready"


def test_embed_document_skips_processing_document(tmp_path, monkeypatch):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "AI in healthcare."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "AI in healthcare."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_db)

    update_document_embedding_status(
        document_id, "processing", test_db
    )

    started_at = get_document(
        document_id, test_db
    )["embedding_started_at"]

    def fake_embed_texts(texts):
        raise AssertionError("Embedding model should not be called")

    monkeypatch.setattr(
        "app.document_embeddings.embed_texts",
        fake_embed_texts
    )

    result = embed_document(document_id, test_db)

    assert result == 0

    document = get_document(document_id, test_db)

    assert document["embedding_status"] == "processing"
    assert document["embedding_started_at"] == started_at



def test_retry_stale_document_recovers_embeddings(tmp_path, monkeypatch):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "AI in healthcare."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "AI in healthcare."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_db)
    old_token = claim_document_for_embedding(document_id, test_db)

    with closing(get_connection(test_db)) as conn:
        with conn:
            conn.execute(
                """
                UPDATE documents
                SET embedding_started_at =
                    strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-120 minutes')
                WHERE id = ?
                """,
                (document_id,)
            )

    monkeypatch.setattr(
        "app.document_embeddings.embed_texts",
        lambda texts: np.array(
            [[0.1, 0.2, 0.3]],
            dtype=np.float32
        )
    )

    result = retry_stale_document(document_id, 30, test_db)

    assert result == 1
    assert get_document(document_id, test_db)["embedding_status"] == "ready"

    chunk_id = get_document_chunks(document_id, test_db)[0]["id"]
    restored = get_chunk_embedding(chunk_id, MODEL_NAME, test_db)

    np.testing.assert_array_equal(
        restored,
        np.array([0.1, 0.2, 0.3], dtype=np.float32)
    )

    assert finish_document_embedding(
        document_id, old_token, "failed", test_db
    ) is False
