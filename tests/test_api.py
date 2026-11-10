from fastapi.testclient import TestClient
from app.main import app
import pymupdf
import pytest
from app.main import get_db_path
from app.database import get_connection, init_db, get_document

@pytest.fixture(autouse=True)
def test_database(tmp_path):
    test_db = tmp_path / "test_evidence.db"

    init_db(test_db)
    
    app.dependency_overrides[get_db_path] = lambda: test_db

    yield test_db

    app.dependency_overrides.pop(get_db_path, None)


@pytest.fixture(autouse=True)
def mock_background_embeddings(monkeypatch):
    def fake_embed_document(document_id, db_path=None):
        return 0

    monkeypatch.setattr(
        "app.main.embed_document",
        fake_embed_document
    )


client = TestClient(app)

def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_invalid_file_type():
    response = client.post(
        "/documents/upload",
        files={
            "file": ("example.txt", b"Hello Evidence AI", "text/plain")
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only PDF files are allowed"


def test_valid_pdf_upload():
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Evidence AI test document")

    pdf_bytes = document.tobytes()
    document.close()

    response = client.post(
        "/documents/upload",
        files={
            "file": ("test.pdf", pdf_bytes, "application/pdf")
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["filename"] == "test.pdf"
    assert data["total_pages"] == 1
    assert data["total_chunks"] >= 1
    assert "Evidence AI" in data["first_page_preview"]


def test_document_storage(test_database):
    from contextlib import closing

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Evidence AI storage test")

    pdf_bytes = document.tobytes()
    document.close()

    response = client.post(
        "/documents/upload",
        files={
            "file": ("storage_test.pdf", pdf_bytes, "application/pdf")
        }
    )

    assert response.status_code == 200

    data = response.json()
    document_id = data["document_id"]

    with closing(get_connection(test_database)) as conn:
        documents = conn.execute(
            "SELECT COUNT(*) FROM documents WHERE id = ?",
            (document_id,)
        ).fetchone()[0]

        chunks = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE document_id = ?",
            (document_id,)
        ).fetchone()[0]

    assert documents == 1
    assert chunks == data["total_chunks"]
    assert chunks >= 1


def test_get_existing_document(test_database):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Evidence AI retrieval test")

    pdf_bytes = document.tobytes()
    document.close()

    upload_response = client.post(
        "/documents/upload",
        files={
            "file": ("retrieval_test.pdf", pdf_bytes, "application/pdf")
        }
    )

    assert upload_response.status_code == 200

    document_id = upload_response.json()["document_id"]

    response = client.get(f"/documents/{document_id}")

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == document_id
    assert data["filename"] == "retrieval_test.pdf"
    assert data["total_pages"] == 1
    assert "created_at" in data
    assert "embedding_started_at" in data
    assert data["embedding_started_at"] is None


def test_get_nonexistent_document():
    response = client.get("/documents/nonexistent-document")

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found"


def test_pdf_upload_uses_sentence_aware_chunking(test_database):
    from contextlib import closing

    # Two sentences: 80 words and 50 words.
    first_sentence = " ".join(f"alpha{i}" for i in range(1, 81)) + "."
    second_sentence = " ".join(f"beta{i}" for i in range(1, 51)) + "."
    text = first_sentence + " " + second_sentence

    document = pymupdf.open()
    page = document.new_page(width=595, height=842)

    # Insert text with automatic line wrapping.
    page.insert_textbox(
        pymupdf.Rect(50, 50, 545, 792),
        text,
        fontsize=10
    )

    pdf_bytes = document.tobytes()
    document.close()

    response = client.post(
        "/documents/upload",
        files={
            "file": ("sentences.pdf", pdf_bytes, "application/pdf")
        }
    )

    assert response.status_code == 200

    document_id = response.json()["document_id"]

    with closing(get_connection(test_database)) as conn:
        rows = conn.execute(
            "SELECT text FROM chunks WHERE document_id = ? ORDER BY rowid",
            (document_id,)
        ).fetchall()

    chunks = [row[0] for row in rows]

    assert len(chunks) == 2
    assert chunks[0] == first_sentence
    assert chunks[1] == second_sentence


def test_search_endpoint(test_database, monkeypatch):
    import numpy as np
    from app.database import (
        save_document,
        get_document_chunks,
        save_chunk_embedding,
    )
    from app.embeddings import MODEL_NAME

    pages = [{"page": 1, "text": "Artificial intelligence research."}]
    chunks = [{
        "filename": "test.pdf",
        "page": 1,
        "text": "Artificial intelligence research."
    }]

    document_id = save_document("test.pdf", pages, chunks, test_database)
    chunk_id = get_document_chunks(document_id, test_database)[0]["id"]

    save_chunk_embedding(
        chunk_id,
        MODEL_NAME,
        np.array([1.0, 0.0], dtype=np.float32),
        test_database
    )

    monkeypatch.setattr(
        "app.semantic_search.embed_text",
        lambda query: np.array([1.0, 0.0], dtype=np.float32)
    )

    response = client.get(
        "/search",
        params={"query": "AI research", "top_k": 1}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["query"] == "AI research"
    assert data["total_results"] == 1
    assert len(data["results"]) == 1
    assert data["results"][0]["text"] == "Artificial intelligence research."
    assert data["results"][0]["page"] == 1
    assert data["results"][0]["document_id"] == document_id
    assert np.isclose(data["results"][0]["score"], 1.0)


def test_search_invalid_top_k():
    response = client.get(
        "/search",
        params={"query": "AI research", "top_k": 0}
    )

    assert response.status_code == 422


def test_search_empty_query():
    response = client.get(
        "/search",
        params={"query": "   "}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Query cannot be empty"


def test_upload_triggers_background_embeddings(test_database, monkeypatch):
    calls = []

    def fake_embed_document(document_id, db_path=None):
        calls.append((document_id, db_path))

    monkeypatch.setattr(
        "app.main.embed_document",
        fake_embed_document
    )

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Evidence AI background embedding test")

    pdf_bytes = document.tobytes()
    document.close()

    response = client.post(
        "/documents/upload",
        files={
            "file": ("background_test.pdf", pdf_bytes, "application/pdf")
        }
    )

    assert response.status_code == 200

    document_id = response.json()["document_id"]

    assert len(calls) == 1
    assert calls[0][0] == document_id
    assert calls[0][1] == test_database


def test_empty_pdf_has_failed_embedding_status(test_database):
    from app.database import get_document

    document = pymupdf.open()
    document.new_page()

    pdf_bytes = document.tobytes()
    document.close()

    response = client.post(
        "/documents/upload",
        files={
            "file": ("empty.pdf", pdf_bytes, "application/pdf")
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_chunks"] == 0

    stored_document = get_document(
        data["document_id"],
        test_database
    )

    assert stored_document["embedding_status"] == "failed"