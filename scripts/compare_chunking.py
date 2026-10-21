from app.chunking import chunk_text, chunk_text_by_sentences

text = (
    "Η τεχνητή νοημοσύνη χρησιμοποιείται ολοένα περισσότερο στην ιατρική. "
    "Τα μοντέλα μηχανικής μάθησης μπορούν να αναλύουν μεγάλες ποσότητες δεδομένων. "
    "Ωστόσο, η αξιοπιστία τους εξαρτάται από την ποιότητα της εκπαίδευσης. "
    "Η αξιολόγηση είναι απαραίτητη για τη χρήση τους σε πραγματικά περιβάλλοντα. "
    "Τα συστήματα πρέπει επίσης να παρέχουν διαφάνεια και τεκμηρίωση."
)

word_chunks = chunk_text(text, chunk_size=20, overlap=5)
sentence_chunks = chunk_text_by_sentences(
    text, chunk_size=20, overlap=5
)

print("\nWORD-BASED CHUNKING")
for i, chunk in enumerate(word_chunks, 1):
    print(f"\nChunk {i}: {chunk}")

print("\nSENTENCE-AWARE CHUNKING")
for i, chunk in enumerate(sentence_chunks, 1):
    print(f"\nChunk {i}: {chunk}")