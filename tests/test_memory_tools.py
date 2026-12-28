import json
from datetime import date
from unittest.mock import ANY, Mock, patch
from uuid import uuid4

import pytest
from pydantic import ValidationError

from backend.agent import execute_tool_calls
from backend.citations import validate_citations
from backend.llm import chat_with_tools
from backend.tools import execute_tool

CUTOFF = date(2026, 12, 28)

def test_memory_tool_registration():
    # Mock the model request
    with patch(
        "backend.llm.request_completion"
    ) as request:

        request.return_value.choices = [
            Mock(
                message=Mock(content="OK")
            )
        ]

        # Execute the model interface
        chat_with_tools([
            {
                "role": "user",
                "content": "Check cash flow.",
            }
        ])

    # Extract registered tool definitions
    tools = request.call_args.kwargs["tools"]

    names = [
        tool["function"]["name"]
        for tool in tools
    ]

    # Verify that the memory tool is registered once
    assert names.count("search_memories") == 1

@pytest.mark.parametrize(
    "changes",
    [
        {"company": "Other"},
        {"cutoff_date": "2030-01-01"},
        {"include_synthetic": True},
        {"query": "   "},
        {"query": "x" * 201},
        {"top_k": 0},
        {"top_k": 6},
        {"top_k": True},
    ],
)
def test_invalid_memory_arguments(changes):

    # Mock the underlying retrieval function
    with patch(
        "backend.tools.search_memories"
    ) as search:

        # Reject invalid model arguments
        with pytest.raises(ValidationError):
            execute_tool(
                tool_name="search_memories",
                arguments={
                    "query": "cash",
                    **changes,
                },
                session=Mock(),
                company="Apple",
                cutoff_date=CUTOFF,
            )

        # Ensure invalid requests never reach retrieval
        search.assert_not_called()

def test_memory_citation_boundary():
    # Generate independent evidence IDs
    old_id = str(uuid4())
    current_id = str(uuid4())

    # Simulate evidence retrieved in the current task
    seen = {current_id}

    messages = []

    # Simulate a model-generated tool call
    call = Mock(id="call-1")

    call.function.name = "search_memories"

    call.function.arguments = json.dumps({
        "query": "cash",
    })

    message = Mock(tool_calls=[call])

    message.model_dump.return_value = {
        "role": "assistant",
    }

    # Mock historical memory retrieval
    with patch(
        "backend.tools.search_memories"
    ) as search:

        search.return_value = [
            {
                "content": "x" * 801,
                "source_cutoff_date": "2024-12-31",
                "score": 1,
                "evidence_ids": [old_id],
            }
        ]

        # Execute the actual agent tool handler
        execute_tool_calls(
            message=message,
            messages=messages,
            company="Apple",
            cutoff_date=CUTOFF,
            seen_chunk_ids=seen,
            seen_tool_calls=set(),
            tool_timings=[],
        )

        # Verify backend-controlled retrieval arguments
        search.assert_called_once_with(
            session=ANY,
            company="Apple",
            query="cash",
            cutoff_date=CUTOFF,
            top_k=3,
            include_synthetic=False,
        )

    # Extract the memory returned to the model
    row = json.loads(
        messages[-1]["content"]
    )[0]

    # Verify memory length limits
    assert row["content"] == "x" * 800
    assert row["truncated"] is True

    # Verify historical evidence isolation
    assert "evidence_ids" not in row
    assert seen == {current_id}

    # Reject historical citations
    check = validate_citations(
        f"[chunk:{old_id}]",
        seen,
    )

    assert check["unknown_citations"] == [old_id]
    assert not check["is_valid"]

    # Accept evidence retrieved in the current task
    assert validate_citations(
        f"[chunk:{current_id}]",
        seen,
    )["is_valid"]