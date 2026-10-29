from app.chunking import chunk_text, chunk_text_by_sentences


def test_sentence_aware_chunking():
    text = (
        "Artificial intelligence is transforming healthcare. "
        "Machine learning helps doctors analyze medical data. "
        "Reliable AI systems require careful evaluation."
    )

    chunks = chunk_text_by_sentences(text, chunk_size=12, overlap=0)

    assert len(chunks) == 2
    assert chunks[0].endswith("medical data.")
    assert chunks[1] == "Reliable AI systems require careful evaluation."


def test_word_based_chunking():
    text = "one two three four five six seven eight nine ten"

    chunks = chunk_text(text, chunk_size=5, overlap=2)

    assert len(chunks) == 3
    assert chunks[0] == "one two three four five"
    assert chunks[1] == "four five six seven eight"


def test_sentence_overlap():
    text = (
        "Python is a programming language. "
        "AI models can process text. "
        "Embeddings help us find relevant information."
    )

    chunks = chunk_text_by_sentences(
        text,
        chunk_size=12,
        overlap=5
    )

    assert len(chunks) == 2
    assert chunks[0] == (
        "Python is a programming language. "
        "AI models can process text."
    )
    assert chunks[1] == (
        "AI models can process text. "
        "Embeddings help us find relevant information."
    )


def test_long_sentence_chunking():
    text = " ".join(["Python"] * 250)

    chunks = chunk_text_by_sentences(
        text,
        chunk_size=100,
        overlap=20
    )

    assert len(chunks) == 3
    assert all(len(chunk.split()) <= 100 for chunk in chunks)
    assert [len(chunk.split()) for chunk in chunks] == [100, 100, 90]


from app.chunking import split_sentences


def test_greek_sentence_splitting():
    text = (
        "Η τεχνητή νοημοσύνη εξελίσσεται. "
        "Μπορεί να κατανοεί ελληνικά κείμενα; "
        "Ναι, αλλά χρειάζεται αξιολόγηση!"
    )

    sentences = split_sentences(text)

    assert len(sentences) == 3
    assert sentences[0] == "Η τεχνητή νοημοσύνη εξελίσσεται."
    assert sentences[1] == "Μπορεί να κατανοεί ελληνικά κείμενα;"
    assert sentences[2] == "Ναι, αλλά χρειάζεται αξιολόγηση!"


def test_long_sentence_preserves_overlap():
    text = " ".join(f"word{i}" for i in range(1, 121))

    chunks = chunk_text_by_sentences(
        text,
        chunk_size=100,
        overlap=20
    )

    assert len(chunks) == 2
    assert len(chunks[0].split()) == 100
    assert len(chunks[1].split()) == 40

    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    assert chunks[1].split()[-1] == "word120"


def test_long_sentence_followed_by_short_sentence():
    text = (
        " ".join(f"word{i}" for i in range(1, 121))
        + ". This is the final sentence."
    )

    chunks = chunk_text_by_sentences(
        text,
        chunk_size=100,
        overlap=20
    )

    assert len(chunks) == 2
    assert len(chunks[0].split()) == 100
    assert len(chunks[1].split()) == 45

    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    assert chunks[1].endswith("This is the final sentence.")