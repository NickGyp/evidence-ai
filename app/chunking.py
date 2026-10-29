import re 

def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())

    if not text:
        return []

    sentences = re.split(r"(?<=[.!?;])\s+", text)

    return [sentence for sentence in sentences if sentence.strip()]


def chunk_text_by_sentences(
    text: str,
    chunk_size: int = 100,
    overlap: int = 20
):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap")

    sentences = split_sentences(text)

    # Split exceptionally long sentences into smaller pieces.
    units = []
    for sentence in sentences:
        words = sentence.split()

        if len(words) > chunk_size:
            step = chunk_size - overlap

            for start in range(0, len(words), step):
                unit = " ".join(words[start:start+chunk_size])
                units.append(unit)

                if start+chunk_size >= len(words):
                    break

        else:
            units.append(sentence)

    chunks = []
    current_chunk = []
    current_words = 0

    for unit in units:
        unit_words = len(unit.split())

        if current_chunk and current_words + unit_words > chunk_size:
            chunks.append(" ".join(current_chunk))

            # Preserve complete units from the previous chunk.
            overlap_units = []
            overlap_words = 0

            for previous in reversed(current_chunk):
                word_count = len(previous.split())

                if overlap_words + word_count > overlap:
                    break

                overlap_units.insert(0, previous)
                overlap_words += word_count

            current_chunk = overlap_units
            current_words = overlap_words

            # Remove overlap if it prevents the next unit from fitting.
            while current_chunk and current_words + unit_words > chunk_size:
                removed = current_chunk.pop(0)
                current_words -= len(removed.split())

        current_chunk.append(unit)
        current_words += unit_words

    if current_chunk:
        final_chunk = " ".join(current_chunk)

        if not chunks or final_chunk != chunks[-1]:
            chunks.append(final_chunk)

    return chunks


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
        text_chunks = chunk_text_by_sentences(page["text"])

        for chunk in text_chunks:
            all_chunks.append({
                "filename": filename,
                "page": page["page"],
                "text": chunk
            })

    return all_chunks