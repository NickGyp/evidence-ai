import pymupdf

def extract_pdf_text(pdf_bytes: bytes):
    document = pymupdf.open(stream=pdf_bytes, filetype="pdf")

    pages = []

    for page_number, page in enumerate(document):
        text = page.get_text()

        pages.append({
            "page": page_number+1,
            "text": text
        })

    document.close()

    return pages