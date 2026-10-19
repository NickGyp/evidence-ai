from fastapi import FastAPI, UploadFile, File, HTTPException
from app.pdf_processor import extract_pdf_text
import pymupdf
from app.chunking import chunk_pages

app = FastAPI(
    title = "Evidence AI",
    description = "Evidence-grounded document research assistant",
    version = "0.1.0"
)

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):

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

    return {
        "filename": file.filename,
        "size_bytes": len(contents),
        "total_pages": len(pages),
        "first_page_overview": pages[0]["text"][:300] if pages else "",
        "total_chunks": len(chunks)
    }