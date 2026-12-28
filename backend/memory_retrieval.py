from datetime import date, datetime, time, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import ResearchMemory
from backend.retrieval import extract_keywords


def search_memories(
    session: Session,
    *,
    company: str,
    query: str,
    cutoff_date: date,
    top_k: int = 5,
    include_synthetic: bool = False,
) -> list[dict]:

    # Validate the retrieval limit
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise ValueError(
            "top_k must be an integer from 1 to 20."
        )

    # Extract unique query keywords
    keywords = extract_keywords(query)

    if not keywords:
        return []

    # Build the end-of-day cutoff timestamp
    cutoff = datetime.combine(
        cutoff_date,
        time.max,
        tzinfo=timezone.utc,
    )

    # Filter eligible research memories
    statement = select(ResearchMemory).where(
        ResearchMemory.company == company,
        ResearchMemory.deleted_at.is_(None),
        ResearchMemory.source_cutoff_date <= cutoff_date,
        ResearchMemory.confirmed_at <= cutoff,
    )

    # Exclude synthetic memories by default
    if include_synthetic is not True:
        statement = statement.where(
            ResearchMemory.is_synthetic.is_(False)
        )

    # Prioritize recent memories with deterministic ordering
    statement = statement.order_by(
        ResearchMemory.confirmed_at.desc(),
        ResearchMemory.id.asc(),
    )

    results = []

    # Calculate keyword relevance
    for memory in session.scalars(statement):
        content = memory.content.lower()

        score = sum(
            word in content
            for word in keywords
        )

        # Skip irrelevant memories
        if not score:
            continue

        # Build a structured memory result
        results.append({
            "memory_id": memory.id,
            "company": memory.company,
            "content": memory.content,
            "score": score,
            "source_task_id": memory.source_task_id,
            "report_version": memory.report_version,
            "source_cutoff_date": (
                memory.source_cutoff_date.isoformat()
            ),
            "confirmed_at": (
                memory.confirmed_at.isoformat()
            ),
            "evidence_ids": memory.evidence_ids,
            "is_synthetic": memory.is_synthetic,
        })

    # Sort by relevance score
    results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    # Return the most relevant memories
    return results[:top_k]

if __name__ == "__main__":
    import json

    from backend.database import engine

    # Define a memory retrieval test
    company = "Apple"
    query = "operating cash flow"

    with Session(engine) as session:

        # Retrieve eligible research memories
        memories = search_memories(
            session=session,
            company=company,
            query=query,
            cutoff_date=date(2026, 12, 28),
            top_k=5,
            include_synthetic=True,
        )

        # Print retrieval results
        print("\n" + "=" * 50)
        print("Long-term Memory Retrieval")
        print("=" * 50)

        print(f"Company: {company}")
        print(f"Query: {query}")
        print(f"Retrieved memories: {len(memories)}")

        print(
            json.dumps(
                memories,
                ensure_ascii=False,
                indent=4,
            )
        )