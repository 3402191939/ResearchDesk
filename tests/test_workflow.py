from datetime import date
from unittest.mock import patch

import pytest

from backend.workflow import graph
from backend.review import ReviewResult
from backend.exceptions import LLMError, DatabaseError

@pytest.fixture
def initial_state():
    return {
        "task_id": "test-001",
        "company": "Apple",
        "question": "Analyze Apple's cash flow risks.",
        "cutoff_date": date(2024, 12, 31),
        "stage": "created",
        "research_round": 0,
        "evidence_ids": [],
    }

@pytest.fixture
def analysis_result():
    return {
        "status": "completed",
        "report": "Operating cash flow declined in Q2.",
        "evidence_ids": [
            "9251e5e4-c035-49ea-838c-a19db493c263"
        ],
        "cited_ids": [
            "9251e5e4-c035-49ea-838c-a19db493c263"
        ],
        "metrics": {
            "model_calls": 5,
            "tool_rounds": 4,
            "tool_executions": 6,
            "successful_tools": 6,
            "failed_tools": 0,
            "citation_retries": 0,
            "prompt_tokens": 5000,
            "completion_tokens": 1000,
            "total_tokens": 6000,
            "missing_usage_rounds": 0,
            "model_seconds": 10.0,
            "tool_seconds": 0.2,
            "task_seconds": 10.5,
        },
        "error": None,
        "elapsed_seconds": 10.5,
    }

@pytest.fixture
def review_evidence():
    return [
        {
            "chunk_id": "9251e5e4-c035-49ea-838c-a19db493c263",
            "document_id": "test-document-001",
            "title": "Apple 2024 Annual Report",
            "source": "Synthetic Test Data",
            "published_at": "2024-10-01",
            "version": "v1",
            "is_synthetic": True,
            "text": (
                "Operating cash flow declined during "
                "the second quarter of 2024."
            ),
        }
    ]

def test_workflow_success(
    initial_state,
    analysis_result,
    review_evidence,
):
    # Simulate a successful risk review
    review = ReviewResult(
        review_feedback="The research conclusions are consistent with the evidence.",
        issues=[],
        needs_more_research=False,
        search_queries=[],
    )

    # Mock external dependencies
    with (
        patch(
            "backend.workflow.execute_research_task",
            return_value=analysis_result,
        ) as mock_analysis,

        patch(
            "backend.workflow.load_review_evidence",
            return_value=review_evidence,
        ) as mock_evidence,

        patch(
            "backend.workflow.run_review",
            return_value=(review, 500),
        ) as mock_review,
    ):
        # Execute the actual LangGraph workflow
        result = graph.invoke(initial_state)

    # Validate workflow state
    assert result["stage"] == "drafted"
    assert result["research_round"] == 1
    assert result["needs_more_research"] is False
    assert result["review_issues"] == []
    assert result["review_tokens"] == 500
    assert result["report"] == analysis_result["report"]

    # Validate function calls
    mock_analysis.assert_called_once()
    mock_evidence.assert_called_once()
    mock_review.assert_called_once()

@pytest.fixture
def workflow_mocks(analysis_result, review_evidence):
    with (
        patch(
            "backend.workflow.execute_research_task",
            return_value=analysis_result,
        ) as analysis,

        patch(
            "backend.workflow.load_review_evidence",
            return_value=review_evidence,
        ) as evidence,

        patch(
            "backend.workflow.run_review",
        ) as review,
    ):
        yield analysis, evidence, review

def test_needs_more_research(
    initial_state,
    workflow_mocks,
):
    analysis, _, review = workflow_mocks

    # Simulate a request for additional research
    review.return_value = (
        ReviewResult(
            review_feedback="More evidence is needed.",
            issues=[
                "Missing operating cash flow amount."
            ],
            needs_more_research=True,
            search_queries=[
                "Apple operating cash flow 2024"
            ],
        ),
        350,
    )

    # Execute workflow
    result = graph.invoke(initial_state)

    # Validate the research limit
    assert result["stage"] == "drafted"
    assert result["needs_more_research"] is True
    assert result["research_round"] == 2

    # Only two research rounds are allowed
    assert analysis.call_count == 2
    assert review.call_count == 2

    # Preserve unresolved issues
    assert (
        "Missing operating cash flow amount."
        in result["report"]
    )

def test_analysis_failure(
    initial_state,
    workflow_mocks,
):
    analysis, evidence, review = workflow_mocks

    # Simulate an analysis failure
    error = LLMError(
        error_type="model_timeout",
        message="Analysis timed out.",
        retryable=True,
    )

    analysis.return_value = {
        "status": "failed",
        "report": None,
        "error": error.to_dict(),
    }

    # Execute workflow
    result = graph.invoke(initial_state)

    # Validate failure state
    assert result["stage"] == "failed"
    assert result["error"] == error.to_dict()
    assert "report" not in result

    # Ensure subsequent operations were skipped
    evidence.assert_not_called()
    review.assert_not_called()

def test_review_timeout(
    initial_state,
    workflow_mocks,
):
    _, evidence, review = workflow_mocks

    # Simulate a model timeout exception
    review.side_effect = LLMError(
        error_type="model_timeout",
        message="Review timed out.",
        retryable=True,
    )

    # Execute workflow
    result = graph.invoke(initial_state)

    # Validate failure state
    assert result["stage"] == "failed"

    assert (
        result["error"]["error_type"]
        == "model_timeout"
    )

    assert result["error"]["retryable"] is True

    assert "report" not in result

    # Validate function calls
    evidence.assert_called_once()
    review.assert_called_once()

def test_missing_evidence(
    initial_state,
    workflow_mocks,
):
    _, evidence, review = workflow_mocks

    # Simulate missing evidence
    evidence.side_effect = DatabaseError(
        error_type="review_evidence_unavailable",
        message="Evidence is missing.",
    )

    # Execute workflow
    result = graph.invoke(initial_state)

    # Validate failure state
    assert result["stage"] == "failed"

    assert (
        result["error"]["error_type"]
        == "review_evidence_unavailable"
    )

    assert "report" not in result

    # Validate function calls
    evidence.assert_called_once()
    review.assert_not_called()

def test_review_fields(
    initial_state,
    analysis_result,
    workflow_mocks,
):
    _, evidence, review = workflow_mocks

    feedback = "Keep the synthetic data warning."

    issues = [
        "Synthetic data only."
    ]

    # Simulate review results
    review.return_value = (
        ReviewResult(
            review_feedback=feedback,
            issues=issues,
            needs_more_research=False,
            search_queries=[],
        ),
        None,
    )

    # Execute workflow
    result = graph.invoke(initial_state)

    # Validate review fields
    assert result["stage"] == "drafted"
    assert result["review_feedback"] == feedback
    assert result["review_issues"] == issues
    assert result["needs_more_research"] is False
    assert result["search_queries"] == []
    assert result["review_tokens"] is None

    # Ensure previous metrics are preserved
    assert result["metrics"] == analysis_result["metrics"]

    # Validate evidence ID transmission
    assert (
        evidence.call_args.kwargs["evidence_ids"]
        == analysis_result["evidence_ids"]
    )

def test_followup_success(
    initial_state,
    workflow_mocks,
):
    analysis, _, review = workflow_mocks

    # Simulate two different review decisions
    review.side_effect = [
        (
            ReviewResult(
                review_feedback="Check cash flow.",
                issues=["Missing amount."],
                needs_more_research=True,
                search_queries=[
                    "Apple cash flow 2024"
                ],
            ),
            350,
        ),
        (
            ReviewResult(
                review_feedback="Resolved.",
                issues=[],
                needs_more_research=False,
                search_queries=[],
            ),
            200,
        ),
    ]

    # Execute workflow
    result = graph.invoke(initial_state)

    # Validate final state
    assert result["stage"] == "drafted"
    assert result["needs_more_research"] is False
    assert result["research_round"] == 2

    # Validate research history
    assert len(result["round_history"]) == 2

    # Validate execution counts
    assert analysis.call_count == 2
    assert review.call_count == 2

    # Verify that feedback reached the second research round
    assert (
        "Apple cash flow 2024"
        in analysis.call_args.kwargs["question"]
    )

    # Preserve the original user question
    assert result["question"] == initial_state["question"]