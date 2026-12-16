import re
from datetime import date
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import Document, DocumentChunk

def extract_keywords(query: str) -> list[str]:
    # Convert text to lowercase
    query = query.lower()

    # Extract English words, numbers and Chinese text
    keywords = re.findall(
        r"[a-z0-9]+|[\u4e00-\u9fff]+",
        query,
    )

    # Remove duplicate keywords
    return list(dict.fromkeys(keywords))

def calculate_score(text: str, keywords: list[str], ) -> int:
    # Convert text to lowercase
    text = text.lower()

    # Initialize relevance score
    score = 0

    # Count keyword occurrences
    for keyword in keywords:
        score += text.count(keyword)

    return score

def get_candidate_chunks(session: Session, company: str, cutoff_date: date, ):
    # Build query statement
    statement = (
        select(DocumentChunk, Document)
        .join(
            Document,
            DocumentChunk.document_id == Document.id,
        )
        .where(
            Document.company == company,
            Document.published_at <= cutoff_date,
        )
    )
    # Execute query
    results = session.execute(statement).all()
    return results

def retrieve_evidence(
    session: Session,
    company: str,
    query: str,
    cutoff_date: date,
    top_k: int = 5,
):
    # Validate top_k
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    # Extract query keywords
    keywords = extract_keywords(query)

    if not keywords:
        return []

    # Get candidate chunks
    candidates = get_candidate_chunks(
        session,
        company,
        cutoff_date,
    )

    # Calculate relevance scores
    scored_chunks = []

    for chunk, document in candidates:
        score = calculate_score(chunk.text, keywords)

        if score > 0:
            scored_chunks.append({
                "chunk": chunk,
                "document": document,
                "score": score,
            })

    # Sort by relevance score
    scored_chunks.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    # Select top-k results
    top_results = scored_chunks[:top_k]

    # Build structured evidence
    evidence = []

    for item in top_results:
        chunk = item["chunk"]
        document = item["document"]
        evidence.append({
            "chunk_id": chunk.id,
            "document_id": document.id,
            "company": document.company,
            "title": document.title,
            "source": document.source,
            "published_at": document.published_at,
            "version": document.version,
            "is_synthetic": document.is_synthetic,
            "chunk_index": chunk.chunk_index,
            "start": chunk.start,
            "end": chunk.end,
            "text": chunk.text,
            "score": item["score"],
        })
    return evidence