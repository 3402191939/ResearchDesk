from datetime import date, datetime, timezone
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from backend.database import engine
from backend.memory_retrieval import search_memories
from backend.models import ResearchMemory

@pytest.fixture
def search():
    # Generate an independent test company
    company = str(uuid4())

    # Define the research cutoff date
    cutoff = date(2024, 12, 31)

    end = datetime(
        2024, 12, 31,
        23, 59, 59, 999999,
        tzinfo=timezone.utc,
    )

    tomorrow = datetime(
        2025, 1, 1,
        tzinfo=timezone.utc,
    )

    # Open an isolated database session
    with Session(engine) as session:

        # Create temporary memory records
        def add(content, **overrides):
            fields = {
                "company": company,
                "content": content,
                "source_task_id": str(uuid4()),
                "report_version": 1,
                "source_cutoff_date": cutoff,
                "confirmed_at": end,
                "evidence_ids": [str(uuid4())],
                "is_synthetic": False,
            }

            session.add(
                ResearchMemory(
                    **(fields | overrides)
                )
            )

        # Create relevant memories
        add(
            "Operating cash flow",
            confirmed_at=end.replace(hour=10),
        )

        add("Cash flow")
        add("Cash cash cash")

        # Create an irrelevant memory
        add("Revenue growth")

        # Create a synthetic memory
        add(
            "Cash sample",
            is_synthetic=True,
        )

        # Create a memory from another company
        add(
            "Cash outside",
            company=str(uuid4()),
        )

        # Create a deleted memory
        add(
            "Cash deleted",
            deleted_at=end,
        )

        # Create a future research memory
        add(
            "Cash future source",
            source_cutoff_date=tomorrow.date(),
        )

        # Create a future confirmation
        add(
            "Cash future confirmation",
            confirmed_at=tomorrow,
        )

        # Insert temporary records
        session.flush()

        # Provide a reusable search function
        def run(
            query="operating cash flow",
            **options,
        ):
            return search_memories(
                session,
                company=company,
                cutoff_date=cutoff,
                query=query,
                **options,
            )

        yield run

def test_memory_ranking(search):
    # Retrieve relevant memories
    rows = search()

    # Verify ranking and keyword coverage
    assert [
        (row["content"], row["score"])
        for row in rows
    ] == [
        ("Operating cash flow", 3),
        ("Cash flow", 2),
        ("Cash cash cash", 1),
    ]

    # Verify the retrieval limit
    assert search(top_k=2) == rows[:2]

    # Verify recency ordering for equal scores
    assert (
        search("flow")[0]["content"]
        == "Cash flow"
    )

def test_synthetic_filter(search):
    # Exclude synthetic memories by default
    assert search("sample") == []

    # Explicitly allow synthetic memories
    rows = search(
        "sample",
        include_synthetic=True,
    )

    # Verify the retrieved synthetic memory
    assert len(rows) == 1
    assert rows[0]["is_synthetic"] is True

@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        "!!!",
        "unrelated",
    ],
)
def test_no_matches(search, query):
    # Verify empty or irrelevant queries
    assert search(query) == []

@pytest.mark.parametrize(
    "limit",
    [
        0,
        -1,
        21,
        True,
        1.5,
    ],
)
def test_invalid_limit(search, limit):
    # Reject invalid retrieval limits
    with pytest.raises(
        ValueError,
        match="top_k",
    ):
        search(top_k=limit)