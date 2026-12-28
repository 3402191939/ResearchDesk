from datetime import date, datetime, timezone
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from backend.database import engine
from backend.memory import save_memory, delete_memory
from backend.memory_retrieval import search_memories
from backend.models import (
    Document,
    DocumentChunk,
    ResearchMemory,
)

@pytest.fixture
def approved_memory():
    # Generate independent identifiers
    task_id = str(uuid4())
    chunk_id = str(uuid4())

    # Simulate an approved research workflow
    state = {
        "task_id": task_id,
        "stage": "completed",
        "company": "Test Company",
        "cutoff_date": date(2024, 12, 31),
        "report": f"Cash flow declined. [chunk:{chunk_id}]",
        "evidence_ids": [chunk_id],
    }

    # Mock workflow dependencies
    with (
        patch(
            "backend.memory.open_review_graph"
        ) as graph,

        patch(
            "backend.memory.get_review_history"
        ) as history,
    ):
        # Simulate the workflow context manager
        app = graph.return_value.__enter__.return_value

        # Simulate the completed checkpoint
        app.get_state.return_value = Mock(
            values=state,
            next=(),
            config={},
        )

        # Simulate the approved report version
        history.return_value = [
            {
                "action": "approve",
                "version": 2,
            }
        ]

        # Provide valid memory input
        yield state, {
            "task_id": task_id,
            "report_version": 2,
            "content": "Cash flow declined.",
            "evidence_ids": [chunk_id, chunk_id],
            "confirmed": True,
        }

@pytest.mark.parametrize(
    "changes, error",
    [
        (
            {"confirmed": False},
            "Explicit confirmation",
        ),
        (
            {"content": "  "},
            "Memory content",
        ),
        (
            {"evidence_ids": []},
            "Select at least",
        ),
        (
            {"report_version": 1},
            "Report version",
        ),
        (
            {"evidence_ids": [str(uuid4())]},
            "Invalid or uncited",
        ),
    ],
)
def test_invalid_memory(
    approved_memory,
    changes,
    error,
):
    _, data = approved_memory

    # Mock the database session
    session = Mock(spec=Session)

    # Verify invalid memory requests
    with pytest.raises(
        ValueError,
        match=error,
    ):
        save_memory(
            session,
            **(data | changes),
        )

    # Ensure invalid memory is never inserted
    session.add.assert_not_called()

def test_unapproved_task(approved_memory):
    state, data = approved_memory

    # Simulate a task awaiting human review
    state["stage"] = "awaiting_review"

    # Reject memory from unapproved reports
    with pytest.raises(
        ValueError,
        match="Task is not approved",
    ):
        save_memory(
            Mock(spec=Session),
            **data,
        )

def test_memory_rollback(approved_memory):
    state, data = approved_memory

    chunk_id = data["evidence_ids"][0]

    # Open an independent database connection
    with engine.connect() as conn:
        # Start an outer transaction
        transaction = conn.begin()

        try:
            # Bind the session to the transaction
            with Session(
                bind=conn,
                join_transaction_mode="rollback_only",
            ) as session:

                # Create a temporary source document
                doc = Document(
                    company=state["company"],
                    title="Test report",
                    source="Synthetic Test Data",
                    file_path="test.md",
                    published_at=state["cutoff_date"],
                    version="v1",
                    is_synthetic=True,
                )

                session.add(doc)
                session.flush()

                doc_id = doc.id

                # Create a temporary evidence chunk
                session.add(
                    DocumentChunk(
                        id=chunk_id,
                        document_id=doc.id,
                        chunk_index=0,
                        start=0,
                        end=len(data["content"]),
                        text=data["content"],
                    )
                )

                session.flush()

                # Save the research memory
                memory = save_memory(
                    session,
                    **data,
                )

                memory_id = memory.id

                # Verify the generated memory ID
                assert memory_id

                # Reload the record from PostgreSQL
                session.refresh(memory)

                # Verify evidence deduplication
                assert memory.evidence_ids == [chunk_id]

                # Verify synthetic data identification
                assert memory.is_synthetic is True

                # Verify database-generated timestamps
                assert memory.confirmed_at is not None
                assert memory.deleted_at is None

        finally:
            # Remove all temporary database changes
            transaction.rollback()

    # Verify that no test records remain
    with Session(engine) as session:
        assert session.get(
            ResearchMemory,
            memory_id,
        ) is None

        assert session.get(
            DocumentChunk,
            chunk_id,
        ) is None

        assert session.get(
            Document,
            doc_id,
        ) is None

def test_delete_memory():
    # Generate independent test identifiers
    task_id = str(uuid4())
    company = str(uuid4())

    with Session(engine) as session:

        # Create a temporary research memory
        item = ResearchMemory(
            company=company,
            content="Cash flow declined.",
            source_task_id=task_id,
            report_version=1,
            source_cutoff_date=date(2024, 1, 1),
            confirmed_at=datetime(
                2024, 1, 2,
                tzinfo=timezone.utc,
            ),
            evidence_ids=[str(uuid4())],
            is_synthetic=False,
        )

        session.add(item)
        session.flush()

        # Prepare deletion arguments
        args = dict(
            task_id=task_id,
            memory_id=item.id,
            confirmed=True,
        )

        # Define a reusable retrieval function
        def search():
            return search_memories(
                session,
                company=company,
                query="cash",
                cutoff_date=date(2024, 12, 31),
            )

        # Reject deletion without confirmation
        with pytest.raises(
            ValueError,
            match="confirmation",
        ):
            delete_memory(
                session,
                **(args | {"confirmed": False}),
            )

        # Reject deletion using another task ID
        assert not delete_memory(
            session,
            **(args | {"task_id": str(uuid4())}),
        )

        # Verify memory is initially retrievable
        assert len(search()) == 1

        # Delete the memory
        assert delete_memory(session, **args)

        # Reload the database record
        session.refresh(item)

        # Verify soft deletion
        assert item.deleted_at is not None

        # Ensure deleted memories are not retrieved
        assert search() == []

        # Verify idempotent deletion
        assert not delete_memory(session, **args)

        # Remove temporary database changes
        session.rollback()