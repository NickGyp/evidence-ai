from contextlib import closing
import pytest
import numpy as np
import sqlite3
from app.database import (
    get_document_chunks,
    get_chunk_embedding,
    get_connection,
    get_document,
    get_documents_by_embedding_status,
    get_stale_processing_documents,
    init_db,
    save_document,
    save_chunk_embedding,
    get_embeddings_for_search,
    mark_existing_embeddings_ready,
    update_document_embedding_status,
    save_chunk_embeddings_batch,
    claim_document_for_embedding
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


def test_document_has_processing_status(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "Test document."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "Test document."
    }]

    document_id = save_document(
        "test.pdf",
        pages,
        chunks,
        test_db
    )

    document = get_document(document_id, test_db)

    assert document["embedding_status"] == "pending"


def test_embedding_status_migration(tmp_path):
    test_db = tmp_path / "old_evidence.db"

    # Simulate an older database schema.
    with sqlite3.connect(test_db) as conn:
        conn.execute("""
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                total_pages INTEGER NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            INSERT INTO documents (id, filename, total_pages)
            VALUES (?, ?, ?)
        """, ("old-document", "old.pdf", 5))

    # Apply the new schema migration.
    init_db(test_db)

    # Verify that the existing document was preserved.
    document = get_document("old-document", test_db)

    assert document is not None
    assert document["filename"] == "old.pdf"
    assert document["total_pages"] == 5
    assert document["embedding_status"] == "pending"

    # Running the migration twice should also be safe.
    init_db(test_db)
    document = get_document("old-document", test_db)
    assert document["embedding_status"] == "pending"


def test_migration_preserves_existing_embeddings(tmp_path):
    test_db = tmp_path / "old_evidence.db"

    # Create the existing tables.
    init_db(test_db)

    pages = [{"page": 1, "text": "Existing document."}]
    chunks = [{
        "filename": "old.pdf",
        "page": 1,
        "text": "Existing document."
    }]

    document_id = save_document("old.pdf", pages, chunks, test_db)
    chunk_id = get_document_chunks(document_id, test_db)[0]["id"]

    original_vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    save_chunk_embedding(chunk_id, "test-model", original_vector, test_db)

    # Simulate repeated initialization.
    init_db(test_db)

    restored_vector = get_chunk_embedding(chunk_id, "test-model", test_db)
    np.testing.assert_array_equal(restored_vector, original_vector)


def test_migration_with_existing_embeddings(tmp_path):
    test_db = tmp_path / "old_evidence.db"

    # Create an old database without embedding_status.
    with sqlite3.connect(test_db) as conn:
        conn.execute("""
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                total_pages INTEGER NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                page INTEGER NOT NULL,
                text TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE chunk_embeddings (
                chunk_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY (chunk_id, model_name)
            )
        """)

        conn.execute(
            "INSERT INTO documents (id, filename, total_pages) VALUES (?, ?, ?)",
            ("doc-1", "old.pdf", 1)
        )

        conn.execute(
            "INSERT INTO chunks (id, document_id, page, text) VALUES (?, ?, ?, ?)",
            ("chunk-1", "doc-1", 1, "Existing text.")
        )

        vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)

        conn.execute(
            """
            INSERT INTO chunk_embeddings
            (chunk_id, model_name, dimensions, vector)
            VALUES (?, ?, ?, ?)
            """,
            ("chunk-1", "test-model", 3, vector.tobytes())
        )

    # Apply migration.
    init_db(test_db)

    document = get_document("doc-1", test_db)
    restored = get_chunk_embedding("chunk-1", "test-model", test_db)

    assert document["embedding_status"] == "pending"
    np.testing.assert_array_equal(restored, vector)


def test_mark_existing_embeddings_ready(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "Test document."}]

    chunks = [
        {"filename": "test.pdf", "page": 1, "text": "First chunk."},
        {"filename": "test.pdf", "page": 1, "text": "Second chunk."}
    ]

    document_id = save_document("test.pdf", pages, chunks, test_db)
    stored_chunks = get_document_chunks(document_id, test_db)

    vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    # Only the first chunk has an embedding.
    save_chunk_embedding(
        stored_chunks[0]["id"],
        "test-model",
        vector,
        test_db
    )

    mark_existing_embeddings_ready("test-model", test_db)

    document = get_document(document_id, test_db)
    assert document["embedding_status"] == "pending"

    # Now both chunks have embeddings.
    save_chunk_embedding(
        stored_chunks[1]["id"],
        "test-model",
        vector,
        test_db
    )

    mark_existing_embeddings_ready("test-model", test_db)

    document = get_document(document_id, test_db)
    assert document["embedding_status"] == "ready"


def test_update_document_embedding_status(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "Test document."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "Test document."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_db)

    assert get_document(document_id, test_db)["embedding_status"] == "pending"

    update_document_embedding_status(
        document_id,
        "processing",
        test_db
    )

    assert get_document(document_id, test_db)["embedding_status"] == "processing"

    update_document_embedding_status(
        document_id,
        "ready",
        test_db
    )

    assert get_document(document_id, test_db)["embedding_status"] == "ready"


def test_update_document_embedding_status_invalid(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    with pytest.raises(ValueError, match="Invalid embedding status"):
        update_document_embedding_status(
            "some-document-id",
            "completed",
            test_db
        )

    with pytest.raises(ValueError, match="Document not found"):
        update_document_embedding_status(
            "nonexistent-document",
            "ready",
            test_db
        )


def test_get_documents_by_embedding_status(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "Test document."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "Test document."
    }]

    first_id = save_document("first.pdf", pages, chunks, test_db)
    second_id = save_document("second.pdf", pages, chunks, test_db)

    update_document_embedding_status(
        first_id, "processing", test_db
    )

    processing_documents = get_documents_by_embedding_status(
        "processing", test_db
    )

    assert len(processing_documents) == 1
    assert processing_documents[0]["id"] == first_id
    assert processing_documents[0]["embedding_status"] == "processing"
    assert processing_documents[0]["embedding_started_at"] is not None
    assert processing_documents[0]["embedding_started_at"].endswith("Z")

    pending_documents = get_documents_by_embedding_status(
        "pending", test_db
    )

    assert len(pending_documents) == 1
    assert pending_documents[0]["id"] == second_id


def test_embedding_started_at_exists(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    with closing(get_connection(test_db)) as conn:
        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(documents)")
        }

    assert "embedding_started_at" in columns


def test_embedding_started_at_migration(tmp_path):
    test_db = tmp_path / "old_evidence.db"

    # Create an existing database with the previous schema.
    with sqlite3.connect(test_db) as conn:
        conn.execute("""
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                total_pages INTEGER NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                embedding_status TEXT NOT NULL DEFAULT 'pending'
            )
        """)

        conn.execute("""
            INSERT INTO documents
                (id, filename, total_pages, embedding_status)
            VALUES (?, ?, ?, ?)
        """, ("existing-document", "old.pdf", 2, "ready"))

    # Run migration.
    init_db(test_db)

    document = get_document("existing-document", test_db)

    assert document is not None
    assert document["filename"] == "old.pdf"
    assert document["embedding_status"] == "ready"

    with closing(get_connection(test_db)) as conn:
        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(documents)")
        }

        timestamp = conn.execute(
            """
            SELECT embedding_started_at
            FROM documents
            WHERE id = ?
            """,
            ("existing-document",)
        ).fetchone()[0]

    assert "embedding_started_at" in columns
    assert timestamp is None

    # Migration must be safe to run twice.
    init_db(test_db)


def test_embedding_started_at_lifecycle(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "Test document."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "Test document."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_db)

    def get_timestamp():
        with closing(get_connection(test_db)) as conn:
            return conn.execute(
                """
                SELECT embedding_started_at
                FROM documents
                WHERE id = ?
                """,
                (document_id,)
            ).fetchone()[0]

    # A new document has not started processing.
    assert get_timestamp() is None

    update_document_embedding_status(
        document_id, "processing", test_db
    )

    started_at = get_timestamp()

    assert started_at is not None
    assert started_at.endswith("Z")

    update_document_embedding_status(
        document_id, "ready", test_db
    )

    assert get_timestamp() == started_at


def test_get_stale_processing_documents(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "Test document."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "Test document."
    }]

    old_id = save_document("old.pdf", pages, chunks, test_db)
    recent_id = save_document("recent.pdf", pages, chunks, test_db)
    pending_id = save_document("pending.pdf", pages, chunks, test_db)

    update_document_embedding_status(old_id, "processing", test_db)
    update_document_embedding_status(recent_id, "processing", test_db)

    # Simulate an embedding task that started two hours ago.
    with closing(get_connection(test_db)) as conn:
        with conn:
            conn.execute(
                """
                UPDATE documents
                SET embedding_started_at =
                    strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-120 minutes')
                WHERE id = ?
                """,
                (old_id,)
            )

    stale_documents = get_stale_processing_documents(
        older_than_minutes=30,
        db_path=test_db
    )

    assert len(stale_documents) == 1
    assert stale_documents[0]["id"] == old_id
    assert stale_documents[0]["embedding_status"] == "processing"

    # Recent processing and pending documents must not be included.
    assert recent_id not in [doc["id"] for doc in stale_documents]
    assert pending_id not in [doc["id"] for doc in stale_documents]


def test_claim_document_for_embedding(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "Test document."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "Test document."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_db)

    # First attempt should succeed.
    assert claim_document_for_embedding(document_id, test_db) is True

    document = get_document(document_id, test_db)

    assert document["embedding_status"] == "processing"
    assert document["embedding_started_at"] is not None

    started_at = document["embedding_started_at"]

    # Second attempt should fail without changing the timestamp.
    assert claim_document_for_embedding(document_id, test_db) is False

    document = get_document(document_id, test_db)

    assert document["embedding_status"] == "processing"
    assert document["embedding_started_at"] == started_at


def test_claim_ready_document_returns_false(tmp_path):
    test_db = tmp_path / "test_evidence.db"
    init_db(test_db)

    pages = [{"page": 1, "text": "Test document."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "Test document."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_db)

    update_document_embedding_status(
        document_id, "ready", test_db
    )

    assert claim_document_for_embedding(document_id, test_db) is False

    document = get_document(document_id, test_db)

    assert document["embedding_status"] == "ready"
    assert document["embedding_started_at"] is None