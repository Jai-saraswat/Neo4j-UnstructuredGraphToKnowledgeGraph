import re


def split_into_sentence_chunks(text, sentences_per_chunk=100):
    # Split on sentence-ending punctuation followed by whitespace.
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    chunks = []

    for i in range(0, len(sentences), sentences_per_chunk):
        chunk = " ".join(sentences[i:i + sentences_per_chunk])
        chunks.append(chunk)

    return chunks

if __name__ == "__main__":
    for i, chunk in enumerate(chunks):
        print(f"\n===== CHUNK {i + 1} =====")
        print(chunk)
