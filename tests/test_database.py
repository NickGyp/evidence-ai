from contextlib import closing

from app.database import get_connection, init_db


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