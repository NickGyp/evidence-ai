def chunk_text(text: str, chunk_size: int = 100, overlap: int = 20):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap")

    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk_words = words[start:start + chunk_size]
        chunk = " ".join(chunk_words)

        if chunk:
            chunks.append(chunk)

        if start + chunk_size >= len(words):
            break

    return chunks


def chunk_pages(pages: list, filename: str):
    all_chunks = []

    for page in pages:
        text_chunks = chunk_text(page["text"])

        for chunk in text_chunks:
            all_chunks.append({
                "filename": filename,
                "page": page["page"],
                "text": chunk
            })

    return all_chunks