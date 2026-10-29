import sqlite3
from pathlib import Path
from contextlib import closing
import uuid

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
            SELECT id, filename, total_pages, created_at
            FROM documents
            WHERE id = ?
            """,
            (document_id,)
        ).fetchone()

        if document is None:
            return None

        return dict(document)