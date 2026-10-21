from functools import lru_cache
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def load_embedding_model():
    return SentenceTransformer(MODEL_NAME)


def embed_text(text: str):
    model = load_embedding_model()
    return model.encode(text)


def embed_texts(texts: list[str]):
    model = load_embedding_model()
    return model.encode(texts)