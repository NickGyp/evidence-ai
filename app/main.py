from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from app.pdf_processor import extract_pdf_text
import pymupdf
from app.chunking import chunk_pages
from app.database import init_db, save_document, get_document

app = FastAPI(
    title = "Evidence AI",
    description = "Evidence-grounded document research assistant",
    version = "0.1.0"
)


def get_db_path():
    return None


@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    db_path = Depends(get_db_path)
):

    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    contents = await file.read(10 * 1024 * 1024 + 1)

    MAX_FILE_SIZE = 10 * 1024 * 1024

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="PDF file exceeds the 10 MB limit"
        )

    if not contents.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file"
    )

    try:
        pages = extract_pdf_text(contents)
    except pymupdf.FileDataError:
        raise HTTPException(
            status_code = 400,
            detail="The PDF file is invalid or corrupted"
        )

    chunks = chunk_pages(pages, file.filename)
    init_db(db_path)
    document_id = save_document(file.filename, pages, chunks, db_path)

    return {
        "document_id": document_id,
        "filename": file.filename,
        "size_bytes": len(contents),
        "total_pages": len(pages),
        "first_page_preview": pages[0]["text"][:300] if pages else "",
        "total_chunks": len(chunks)
    }


@app.get("/documents/{document_id}")
def retrieve_document(
    document_id: str,
    db_path = Depends(get_db_path)
):
    document = get_document(document_id, db_path)

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    return document