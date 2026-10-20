from fastapi.testclient import TestClient
from app.main import app
import pymupdf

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