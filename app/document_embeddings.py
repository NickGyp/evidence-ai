from app.database import (
    get_document_chunks,
    save_chunk_embeddings_batch,
    update_document_embedding_status,
    claim_document_for_embedding,
)
from app.embeddings import MODEL_NAME, embed_texts


def embed_document(document_id: str, db_path=None):
    chunks = get_document_chunks(document_id, db_path)

    if not chunks:
        return 0

    claimed = claim_document_for_embedding(document_id, db_path)

    if not claimed:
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

        save_chunk_embeddings_batch(
            embeddings,
            MODEL_NAME,
            db_path
        )

    except Exception:
        update_document_embedding_status(
            document_id, "failed", db_path
        )
        raise

    update_document_embedding_status(
        document_id, "ready", db_path
    )

    return len(chunks)