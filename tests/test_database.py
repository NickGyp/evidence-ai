from contextlib import closing
import pytest
import numpy as np
import sqlite3
from app.database import (
    get_document_chunks,
    get_chunk_embedding,
    get_connection,
    init_db,
    save_document,
    save_chunk_embedding,
    get_embeddings_for_search,
    save_chunk_embeddings_batch,
)

def test_chunk_embeddings_table_exists(tmp_path):
    test_db = tmp_path / "test_evidence.db"

    init_db(test_db)

    with closing(get_connection(test_db)) as conn:
        result = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name = 'chunk_embeddings'
            """
        ).fetchone()

    assert result is not None
    assert result[0] == "chunk_embeddings"


def test_save_chunk_embedding(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "Artificial intelligence in healthcare."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "Artificial intelligence in healthcare."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_db)

    with closing(get_connection(test_db)) as conn:
        chunk_id = conn.execute(
            "SELECT id FROM chunks WHERE document_id = ?",
            (document_id,)
        ).fetchone()[0]

    vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    save_chunk_embedding(
        chunk_id,
        "test-model",
        vector,
        test_db
    )

    with closing(get_connection(test_db)) as conn:
        result = conn.execute(
            """
            SELECT model_name, dimensions, vector
            FROM chunk_embeddings
            WHERE chunk_id = ?
            """,
            (chunk_id,)
        ).fetchone()

    assert result is not None
    assert result[0] == "test-model"
    assert result[1] == 3

    restored_vector = np.frombuffer(result[2], dtype=np.float32)
    np.testing.assert_array_equal(restored_vector, vector)


def test_get_chunk_embedding(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "AI in healthcare."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "AI in healthcare."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_db)

    with closing(get_connection(test_db)) as conn:
        chunk_id = conn.execute(
            "SELECT id FROM chunks WHERE document_id = ?",
            (document_id,)
        ).fetchone()[0]

    original_vector = np.array(
        [0.1, 0.2, 0.3],
        dtype=np.float32
    )

    save_chunk_embedding(
        chunk_id,
        "test-model",
        original_vector,
        test_db
    )

    restored_vector = get_chunk_embedding(
        chunk_id,
        "test-model",
        test_db
    )

    np.testing.assert_array_equal(
        restored_vector,
        original_vector
    )


def test_get_nonexistent_chunk_embedding(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    result = get_chunk_embedding(
        "nonexistent-chunk",
        "test-model",
        test_db
    )

    assert result is None


def test_get_document_chunks(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [
        {"page": 1, "text": "First page."},
        {"page": 2, "text": "Second page."}
    ]

    chunks = [
        {"filename": "test.pdf", "page": 1, "text": "First chunk."},
        {"filename": "test.pdf", "page": 2, "text": "Second chunk."}
    ]

    document_id = save_document("test.pdf", pages, chunks, test_db)

    stored_chunks = get_document_chunks(document_id, test_db)

    assert len(stored_chunks) == 2

    assert stored_chunks[0]["document_id"] == document_id
    assert stored_chunks[0]["page"] == 1
    assert stored_chunks[0]["text"] == "First chunk."
    assert stored_chunks[0]["id"]

    assert stored_chunks[1]["page"] == 2
    assert stored_chunks[1]["text"] == "Second chunk."
    assert stored_chunks[1]["id"] != stored_chunks[0]["id"]


def test_save_chunk_embedding_upsert(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "Test document."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "Test document."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_db)
    chunk_id = get_document_chunks(document_id, test_db)[0]["id"]

    first_vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    updated_vector = np.array([0.4, 0.5, 0.6], dtype=np.float32)

    save_chunk_embedding(chunk_id, "test-model", first_vector, test_db)
    save_chunk_embedding(chunk_id, "test-model", updated_vector, test_db)

    restored_vector = get_chunk_embedding(
        chunk_id, "test-model", test_db
    )

    np.testing.assert_array_equal(restored_vector, updated_vector)

    with closing(get_connection(test_db)) as conn:
        count = conn.execute(
            """
            SELECT COUNT(*)
            FROM chunk_embeddings
            WHERE chunk_id = ? AND model_name = ?
            """,
            (chunk_id, "test-model")
        ).fetchone()[0]

    assert count == 1


def test_save_chunk_embeddings_batch_rollback(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "Test document."}]
    chunks = [
        {"filename": "test.pdf", "page": 1, "text": "First chunk."}
    ]

    document_id = save_document("test.pdf", pages, chunks, test_db)
    chunk_id = get_document_chunks(document_id, test_db)[0]["id"]

    embeddings = [
        (chunk_id, np.array([0.1, 0.2, 0.3])),
        ("nonexistent-chunk", np.array([0.4, 0.5, 0.6]))
    ]

    with pytest.raises(sqlite3.IntegrityError):
        save_chunk_embeddings_batch(
            embeddings,
            "test-model",
            test_db
        )

    assert get_chunk_embedding(
        chunk_id,
        "test-model",
        test_db
    ) is None


def test_get_embeddings_for_search(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "AI in healthcare."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "AI in healthcare."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_db)
    chunk_id = get_document_chunks(document_id, test_db)[0]["id"]

    vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    save_chunk_embedding(chunk_id, "test-model", vector, test_db)

    results = get_embeddings_for_search("test-model", test_db)

    assert len(results) == 1

    result = results[0]

    assert result["chunk_id"] == chunk_id
    assert result["document_id"] == document_id
    assert result["filename"] == "test.pdf"
    assert result["page"] == 1
    assert result["text"] == "AI in healthcare."
    assert result["dimensions"] == 3

    restored_vector = np.frombuffer(result["vector"], dtype=np.float32)
    np.testing.assert_array_equal(restored_vector, vector)

    assert get_embeddings_for_search("other-model", test_db) == []