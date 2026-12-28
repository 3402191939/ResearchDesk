import json
from datetime import date
from unittest.mock import Mock, patch
from uuid import uuid4

from backend.agent import run_agent


# Simulate a historical research memory
NOTE = {
    "content": (
        "Q2 2024 operating cash flow "
        "declined year over year."
    ),
    "source_cutoff_date": "2024-09-30",
    "score": 2,
}

def tool_request(name):
    # Create a simulated tool call
    call = Mock(id=str(uuid4()))

    call.function.name = name

    call.function.arguments = json.dumps({
        "query": "cash flow",
    })

    # Create the assistant message
    message = Mock(
        tool_calls=[call],
    )

    message.model_dump.return_value = {
        "role": "assistant",
    }

    return message, None


def answer(text):
    # Simulate a final model response
    return Mock(
        content=text,
        tool_calls=[],
    ), None

def test_memory_only():
    # Mock model and memory retrieval
    with (
        patch(
            "backend.agent.chat_with_tools"
        ) as chat,

        patch(
            "backend.tools.search_memories"
        ) as search,
    ):
        # Return historical memory
        search.return_value = [NOTE]

        # Simulate an unsupported model conclusion
        chat.side_effect = [
            tool_request("search_memories"),
            answer("Q2 cash flow declined."),
        ]

        # Execute the actual agent loop
        result = run_agent(
            "Demo",
            "Check Q2 cash flow.",
            date(2025, 1, 1),
        )

    # Reject conclusions based only on memory
    assert "No original evidence" in result["report"]

    assert "declined" not in result["report"]

    # Verify evidence isolation
    assert result["evidence_ids"] == []
    assert result["cited_ids"] == []

def test_conflicting_memory():
    # Create historical and current evidence IDs
    old_id = str(uuid4())
    new_id = str(uuid4())

    with (
        patch(
            "backend.agent.chat_with_tools"
        ) as chat,

        patch(
            "backend.tools.search_memories"
        ) as search,

        patch(
            "backend.tools.retrieve_evidence"
        ) as evidence,
    ):
        # Historical memory indicates a decline
        search.return_value = [
            {
                **NOTE,
                "evidence_ids": [old_id],
            }
        ]

        # Current evidence indicates an increase
        evidence.return_value = [
            {
                "chunk_id": new_id,
                "text": (
                    "Q2 2024 operating cash flow "
                    "increased year over year."
                ),
            }
        ]

        # Simulate model decisions and citation correction
        chat.side_effect = [
            tool_request("search_memories"),

            tool_request("search_evidence"),

            answer(
                f"Cash flow declined. "
                f"[chunk:{old_id}]"
            ),

            answer(
                f"Cash flow increased. "
                f"[chunk:{new_id}]"
            ),
        ]

        # Execute the actual agent loop
        result = run_agent(
            "Demo",
            "Check Q2 cash flow.",
            date(2025, 1, 1),
        )

    # Verify that citation correction was triggered
    assert result["metrics"]["citation_retries"] == 1

    # Only current evidence should be accepted
    assert result["evidence_ids"] == [new_id]

    assert result["cited_ids"] == [new_id]

    # Ensure tools are disabled during correction
    assert chat.call_args.kwargs["allow_tools"] is False