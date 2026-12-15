def split_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 100,
):
    # Validate chunk parameters
    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    chunks = []
    start = 0

    while start < len(text):
        # Calculate the end position
        end = min(start + chunk_size, len(text))

        # Extract the current chunk
        chunk = {
            "start": start,
            "end": end,
            "text": text[start:end],
        }

        chunks.append(chunk)

        # Stop when reaching the end of the document
        if end == len(text):
            break

        # Calculate the next starting position
        start = end - overlap

    return chunks

if __name__ == "__main__":
    text = "ABCDEFGHIJKLM"

    result = split_text(text, chunk_size=6, overlap=2)

    for chunk in result:
        print(chunk)