from uuid import UUID
from sqlalchemy import func, update
from sqlalchemy.orm import Session

from backend.citations import validate_citations
from backend.models import ResearchMemory
from backend.retrieval import load_review_evidence
from backend.review_history import get_review_history
from backend.workflow import open_review_graph


def save_memory(
    session: Session,
    *,
    task_id: str,
    report_version: int,
    content: str,
    evidence_ids: list[str],
    confirmed: bool,
) -> ResearchMemory:

    # Require explicit human confirmation
    if confirmed is not True:
        raise ValueError(
            "Explicit confirmation is required."
        )

    # Validate memory content
    if not content.strip():
        raise ValueError(
            "Memory content is empty."
        )

    # Require supporting evidence
    if not evidence_ids:
        raise ValueError(
            "Select at least one citation."
        )

    # Validate the task ID
    task_id = str(UUID(task_id))

    # Remove duplicate evidence IDs
    ids = list(dict.fromkeys(evidence_ids))

    # Build the workflow configuration
    config = {
        "configurable": {
            "thread_id": task_id,
        }
    }

    # Retrieve the approved workflow state
    with open_review_graph() as app:
        snapshot = app.get_state(config)
        state = snapshot.values

        # Verify task ownership and completion
        if (
            state.get("task_id") != task_id
            or state.get("stage") != "completed"
            or snapshot.next
        ):
            raise ValueError(
                "Task is not approved."
            )

        # Retrieve the review history
        history = get_review_history(
            app,
            snapshot.config,
        )

    # Verify the approved report version
    if (
        not history
        or history[-1]["action"] != "approve"
        or history[-1]["version"] != report_version
    ):
        raise ValueError(
            "Report version is not approved."
        )

    # Validate citations in the approved report
    check = validate_citations(
        state["report"],
        set(state["evidence_ids"]),
    )

    # Only accept evidence cited in the approved report
    if (
        not check["is_valid"]
        or not set(ids).issubset(
            check["valid_citations"]
        )
    ):
        raise ValueError(
            "Invalid or uncited evidence."
        )

    # Load original evidence from the database
    evidence = load_review_evidence(
        session=session,
        company=state["company"],
        cutoff_date=state["cutoff_date"],
        evidence_ids=ids,
    )

    # Create the long-term memory
    memory = ResearchMemory(
        company=state["company"],
        content=content.strip(),
        source_task_id=task_id,
        report_version=report_version,
        source_cutoff_date=state["cutoff_date"],
        evidence_ids=ids,
        is_synthetic=any(
            item["is_synthetic"]
            for item in evidence
        ),
    )

    # Add the memory to the current transaction
    session.add(memory)

    # Execute the insert without committing
    session.flush()

    return memory

def delete_memory(
    session: Session,
    *,
    task_id: str,
    memory_id: str,
    confirmed: bool,
) -> bool:

    # Require explicit human confirmation
    if confirmed is not True:
        raise ValueError(
            "Explicit confirmation is required."
        )

    # Soft-delete an active memory
    statement = (
        update(ResearchMemory)
        .where(
            ResearchMemory.id == str(UUID(memory_id)),
            ResearchMemory.source_task_id == str(UUID(task_id)),
            ResearchMemory.deleted_at.is_(None),
        )
        .values(
            deleted_at=func.now()
        )
        .returning(
            ResearchMemory.id
        )
    )

    # Return whether a memory was deleted
    return session.scalar(statement) is not None