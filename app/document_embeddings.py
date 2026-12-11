from app.database import (
    get_document_chunks,
    claim_document_for_embedding,
    complete_document_embedding,
    finish_document_embedding,
)
from app.embeddings import MODEL_NAME, embed_texts


def embed_document(document_id: str, db_path=None):
    chunks = get_document_chunks(document_id, db_path)

    if not chunks:
        return 0

    token = claim_document_for_embedding(document_id, db_path)

    if token is None:
        return 0

    try:
        texts = [chunk["text"] for chunk in chunks]
        vectors = embed_texts(texts)

        if len(vectors) != len(chunks):
            raise ValueError(
                "Number of embeddings does not match number of chunks"
            )

        embeddings = [
            (chunk["id"], vector)
            for chunk, vector in zip(chunks, vectors)
        ]

        completed = complete_document_embedding(
            document_id,
            token,
            embeddings,
            MODEL_NAME,
            db_path
        )

        if not completed:
            return 0

    except Exception:
        finish_document_embedding(
            document_id,
            token,
            "failed",
            db_path
        )
        raise

    return len(chunks)