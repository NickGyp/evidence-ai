from fastapi.testclient import TestClient
from app.main import app
import pymupdf
import pytest
from app.main import get_db_path
from app.database import get_connection, init_db

@pytest.fixture(autouse=True)
def test_database(tmp_path):
    test_db = tmp_path / "test_evidence.db"

    init_db(test_db)
    
    app.dependency_overrides[get_db_path] = lambda: test_db

    yield test_db

    app.dependency_overrides.pop(get_db_path, None)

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