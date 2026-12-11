import sqlite3
from pathlib import Path
from contextlib import closing
import uuid
import numpy as np

DB_PATH = Path(__file__).resolve().parent.parent / "evidence.db"

def get_connection(db_path=None):
    path = db_path if db_path is not None else DB_PATH

    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def init_db(db_path=None):
    with closing(get_connection(db_path)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                total_pages INTEGER NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(documents)")
        }

        if "embedding_status" not in columns:
            conn.execute(
                """
                ALTER TABLE documents
                ADD COLUMN embedding_status TEXT NOT NULL DEFAULT 'pending'
                """
            )
        if "embedding_claim_token" not in columns:
            conn.execute(
                """
                ALTER TABLE documents
                ADD COLUMN embedding_claim_token TEXT
                """
            )

        if "embedding_started_at" not in columns:
            conn.execute(
                """
                ALTER TABLE documents
                ADD COLUMN embedding_started_at TEXT
                """
            )

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                page INTEGER NOT NULL,
                text TEXT NOT NULL,
                FOREIGN KEY (document_id)
                    REFERENCES documents(id)
                    ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chunk_embeddings (
                chunk_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY (chunk_id, model_name),
                FOREIGN KEY (chunk_id)
                    REFERENCES chunks(id)
                    ON DELETE CASCADE
            )
        """)

        conn.commit()


def save_document(filename: str, pages: list, chunks: list, db_path=None):
    document_id = str(uuid.uuid4())

    with closing(get_connection(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO documents (id, filename, total_pages)
                VALUES (?, ?, ?)
                """,
                (document_id, filename, len(pages))
            )

            for chunk in chunks:
                chunk_id = str(uuid.uuid4())

                conn.execute(
                    """
                    INSERT INTO chunks (id, document_id, page, text)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        document_id,
                        chunk["page"],
                        chunk["text"]
                    )
                )

    return document_id


def get_document(document_id: str, db_path=None):
    with closing(get_connection(db_path)) as conn:
        conn.row_factory = sqlite3.Row

        document = conn.execute(
            """
            SELECT
                id,
                filename,
                total_pages,
                created_at,
                embedding_status,
                embedding_started_at
            FROM documents
            WHERE id = ?
            """,
            (document_id,)
        ).fetchone()

        if document is None:
            return None

        return dict(document)


def save_chunk_embedding(
    chunk_id: str,
    model_name: str,
    vector: np.ndarray,
    db_path=None
):
    vector = np.asarray(vector, dtype=np.float32)

    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Embedding must be a non-empty 1D vector")

    dimensions = vector.size
    vector_bytes = vector.tobytes()

    with closing(get_connection(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO chunk_embeddings
                    (chunk_id, model_name, dimensions, vector)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(chunk_id, model_name)
                DO UPDATE SET
                    dimensions = excluded.dimensions,
                    vector = excluded.vector
                """,
                (chunk_id, model_name, dimensions, vector_bytes)
            )


def get_chunk_embedding(chunk_id: str, model_name: str, db_path=None):
    with closing(get_connection(db_path)) as conn:
        result = conn.execute(
            """
            SELECT dimensions, vector
            FROM chunk_embeddings
            WHERE chunk_id = ? AND model_name = ?
            """,
            (chunk_id, model_name)
        ).fetchone()

    if result is None:
        return None

    dimensions, vector_bytes = result

    vector = np.frombuffer(vector_bytes, dtype=np.float32).copy()

    if vector.size != dimensions:
        raise ValueError("Stored embedding dimensions do not match")

    return vector


def get_document_chunks(document_id: str, db_path=None):
    with closing(get_connection(db_path)) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute(
            """
            SELECT id, document_id, page, text
            FROM chunks
            WHERE document_id = ?
            ORDER BY rowid
            """,
            (document_id,)
        ).fetchall()

    return [dict(row) for row in rows]


def save_chunk_embeddings_batch(
    embeddings: list,
    model_name: str,
    db_path=None
):
    with closing(get_connection(db_path)) as conn:
        with conn:
            for chunk_id, vector in embeddings:
                vector = np.asarray(vector, dtype=np.float32)

                if vector.ndim != 1 or vector.size == 0:
                    raise ValueError("Embedding must be a non-empty 1D vector")

                conn.execute(
                    """
                    INSERT INTO chunk_embeddings
                        (chunk_id, model_name, dimensions, vector)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(chunk_id, model_name)
                    DO UPDATE SET
                        dimensions = excluded.dimensions,
                        vector = excluded.vector
                    """,
                    (
                        chunk_id,
                        model_name,
                        vector.size,
                        vector.tobytes()
                    )
                )


def get_embeddings_for_search(model_name: str, db_path=None):
    with closing(get_connection(db_path)) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute(
            """
            SELECT
                c.id AS chunk_id,
                c.document_id,
                d.filename,
                c.page,
                c.text,
                e.dimensions,
                e.vector
            FROM chunk_embeddings AS e
            JOIN chunks AS c ON e.chunk_id = c.id
            JOIN documents AS d ON c.document_id = d.id
            WHERE e.model_name = ?
            """,
            (model_name,)
        ).fetchall()

    return [dict(row) for row in rows]


def mark_existing_embeddings_ready(model_name: str, db_path=None):
    with closing(get_connection(db_path)) as conn:
        with conn:
            conn.execute(
                """
                UPDATE documents
                SET embedding_status = 'ready'
                WHERE embedding_status = 'pending'
                  AND EXISTS (
                      SELECT 1
                      FROM chunks AS c
                      WHERE c.document_id = documents.id
                  )
                  AND NOT EXISTS (
                      SELECT 1
                      FROM chunks AS c
                      WHERE c.document_id = documents.id
                        AND NOT EXISTS (
                            SELECT 1
                            FROM chunk_embeddings AS e
                            WHERE e.chunk_id = c.id
                              AND e.model_name = ?
                        )
                  )
                """,
                (model_name,)
            )


def update_document_embedding_status(
    document_id: str,
    status: str,
    db_path=None
):
    allowed_statuses = {"pending", "processing", "ready", "failed"}

    if status not in allowed_statuses:
        raise ValueError("Invalid embedding status")

    with closing(get_connection(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET embedding_status = ?,
                    embedding_started_at = CASE
                        WHEN ? = 'processing'
                        THEN strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                        ELSE embedding_started_at
                    END
                WHERE id = ?
                """,
                (status, status, document_id)
            )

            if cursor.rowcount == 0:
                raise ValueError("Document not found")


def get_documents_by_embedding_status(
    status: str,
    db_path=None
):
    allowed_statuses = {"pending", "processing", "ready", "failed"}

    if status not in allowed_statuses:
        raise ValueError("Invalid embedding status")

    with closing(get_connection(db_path)) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute(
            """
            SELECT id, filename, total_pages, created_at, embedding_status, embedding_started_at
            FROM documents
            WHERE embedding_status = ?
            ORDER BY created_at, id
            """,
            (status,)
        ).fetchall()

    return [dict(row) for row in rows]


def get_stale_processing_documents(
    older_than_minutes: int = 30,
    db_path=None
):
    if older_than_minutes <= 0:
        raise ValueError("older_than_minutes must be greater than zero")

    with closing(get_connection(db_path)) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute(
            """
            SELECT
                id,
                filename,
                embedding_status,
                embedding_started_at
            FROM documents
            WHERE embedding_status = 'processing'
              AND embedding_started_at IS NOT NULL
              AND julianday(embedding_started_at) <
                  julianday('now') - (? / 1440.0)
            ORDER BY embedding_started_at
            """,
            (older_than_minutes,)
        ).fetchall()

    return [dict(row) for row in rows]


def claim_document_for_embedding(document_id: str, db_path=None) -> str | None:
    token = str(uuid.uuid4())

    with closing(get_connection(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET embedding_status = 'processing',
                    embedding_started_at =
                        strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
                    embedding_claim_token = ?
                WHERE id = ?
                  AND embedding_status = 'pending'
                """,
                (token, document_id)
            )

            if cursor.rowcount == 1:
                return token

            return None


def finish_document_embedding(
    document_id: str,
    token: str,
    status: str,
    db_path=None
) -> bool:
    if status not in {"ready", "failed"}:
        raise ValueError("Invalid final embedding status")

    with closing(get_connection(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET embedding_status = ?,
                    embedding_claim_token = NULL
                WHERE id = ?
                  AND embedding_status = 'processing'
                  AND embedding_claim_token = ?
                """,
                (status, document_id, token)
            )

            return cursor.rowcount == 1



def complete_document_embedding(
    document_id: str,
    token: str,
    embeddings: list,
    model_name: str,
    db_path=None
) -> bool:
    with closing(get_connection(db_path)) as conn:
        with conn:
            # Atomically verify ownership and acquire the write lock.
            cursor = conn.execute(
                """
                UPDATE documents
                SET embedding_status = 'ready',
                    embedding_claim_token = NULL
                WHERE id = ?
                  AND embedding_status = 'processing'
                  AND embedding_claim_token = ?
                """,
                (document_id, token)
            )

            if cursor.rowcount != 1:
                return False

            # Find all chunks belonging to this document.
            rows = conn.execute(
                """
                SELECT id
                FROM chunks
                WHERE document_id = ?
                """,
                (document_id,)
            ).fetchall()

            expected_ids = {row[0] for row in rows}
            provided_ids = [chunk_id for chunk_id, _ in embeddings]

            if not expected_ids:
                raise ValueError("Document has no chunks")

            if len(provided_ids) != len(set(provided_ids)):
                raise ValueError("Duplicate chunk IDs")

            if not set(provided_ids).issubset(expected_ids):
                raise ValueError("Chunk does not belong to document")

            if set(provided_ids) != expected_ids:
                raise ValueError("Missing embeddings")

            for chunk_id, vector in embeddings:
                vector = np.asarray(vector, dtype=np.float32)

                if vector.ndim != 1 or vector.size == 0:
                    raise ValueError(
                        "Embedding must be a non-empty 1D vector"
                    )

                conn.execute(
                    """
                    INSERT INTO chunk_embeddings
                        (chunk_id, model_name, dimensions, vector)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(chunk_id, model_name)
                    DO UPDATE SET
                        dimensions = excluded.dimensions,
                        vector = excluded.vector
                    """,
                    (
                        chunk_id,
                        model_name,
                        vector.size,
                        vector.tobytes()
                    )
                )

            return True



def reclaim_stale_document_for_embedding(
    document_id: str,
    older_than_minutes: int = 30,
    db_path=None
) -> str | None:
    if older_than_minutes <= 0:
        raise ValueError("older_than_minutes must be greater than zero")

    new_token = str(uuid.uuid4())

    with closing(get_connection(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET embedding_claim_token = ?,
                    embedding_started_at =
                        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE id = ?
                  AND embedding_status = 'processing'
                  AND embedding_started_at IS NOT NULL
                  AND julianday(embedding_started_at) <
                      julianday('now') - (? / 1440.0)
                """,
                (new_token, document_id, older_than_minutes)
            )

            return new_token if cursor.rowcount == 1 else None
