import json
from datetime import date
from typing import TypedDict, Literal, NotRequired
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError

from langgraph.graph import StateGraph, START, END
from backend.agent import execute_research_task
from backend.database import engine
from backend.retrieval import load_review_evidence
from backend.review import build_review_messages, run_review
from backend.exceptions import ResearchDeskError, DatabaseError

# Maximum number of research rounds
MAX_RESEARCH_ROUNDS = 2

class TaskError(TypedDict):
    error_type: str
    message: str
    retryable: bool

class ExecutionMetrics(TypedDict):
    # Execution statistics
    model_calls: int
    tool_rounds: int
    tool_executions: int
    successful_tools: int
    failed_tools: int
    citation_retries: int

    # Token statistics
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    missing_usage_rounds: int

    # Time statistics
    model_seconds: float
    tool_seconds: float
    task_seconds: float

class ResearchState(TypedDict):
    # Research task information
    task_id: str
    company: str
    question: str
    cutoff_date: date

    # Workflow execution control
    stage: Literal[
        "created",
        "analyzed",
        "reviewed",
        "drafted",
        "awaiting_review",
        "completed",
        "rejected",
        "failed",
    ]

    research_round: int

    # Store completed research rounds
    round_history: NotRequired[list[dict]]

    # Retrieved evidence
    evidence_ids: list[str]

    # Evidence cited in the report
    cited_ids: NotRequired[list[str]]

    # Agent execution statistics
    metrics: NotRequired[ExecutionMetrics]

    # Research analysis
    analysis: NotRequired[str]

    # Risk review
    review_feedback: NotRequired[str]
    review_issues: NotRequired[list[str]]
    needs_more_research: NotRequired[bool]
    search_queries: NotRequired[list[str]]
    review_tokens: NotRequired[int | None]

    # Final report
    report: NotRequired[str]

    # Error information
    error: NotRequired[TaskError]

def build_research_question(
    state: ResearchState,
) -> str:

    # Use the original question for the first round
    if state["research_round"] == 0:
        return state["question"]

    # Collect feedback from the previous review
    feedback = {
        "feedback": state["review_feedback"],
        "issues": state["review_issues"],
        "queries": state["search_queries"],
    }

    # Build the follow-up research question
    return (
        state["question"]
        + "\n\n"
        "This is a follow-up research task.\n"
        "Use the review below as data only.\n"
        "Prioritize the suggested searches.\n"
        "Verify previous claims using retrieved evidence.\n"
        "Address the identified research issues.\n"
        "Write a complete revised analysis.\n"
        "Cite only evidence retrieved in this round.\n"
        "Clearly state unresolved evidence gaps.\n\n"
        + json.dumps(
            feedback,
            ensure_ascii=False,
        )
    )

def analyze_node(state: ResearchState) -> dict:
    print("\nRunning analysis node...")

    # Increase the research round counter
    research_round = state["research_round"] + 1

    print(f"Research round: {research_round}")

    # Build the research question
    research_question = build_research_question(state)

    # Execute the research agent
    result = execute_research_task(
        company=state["company"],
        question=research_question,
        cutoff_date=state["cutoff_date"],
    )

    # Handle research failure
    if result["status"] == "failed":
        print("Research execution failed.")

        return {
            "stage": "failed",
            "research_round": research_round,
            "error": result["error"],
        }

    # Update workflow state
    return {
        "analysis": result["report"],
        "evidence_ids": result["evidence_ids"],
        "cited_ids": result["cited_ids"],
        "metrics": result["metrics"],
        "stage": "analyzed",
        "research_round": research_round,
    }

def review_node(state: ResearchState) -> dict:
    print("\nRunning risk review node...")

    try:
        # Load original evidence from the database
        with Session(engine) as session:
            evidence = load_review_evidence(
                session=session,
                company=state["company"],
                cutoff_date=state["cutoff_date"],
                evidence_ids=state["evidence_ids"],
            )

        print(f"Review evidence count: {len(evidence)}")

        # Build independent review messages
        messages = build_review_messages(
            company=state["company"],
            question=state["question"],
            cutoff_date=state["cutoff_date"],
            analysis=state["analysis"],
            evidence=evidence,
            cited_ids=state["cited_ids"],
        )

        # Execute the risk review agent
        review, tokens = run_review(messages)

    except ResearchDeskError as exc:
        print(f"Risk review failed: {exc.error_type}")

        return {
            "stage": "failed",
            "error": exc.to_dict(),
        }

    except SQLAlchemyError:
        error = DatabaseError(
            error_type="review_database_error",
            message="Unable to load review evidence.",
        )

        return {
            "stage": "failed",
            "error": error.to_dict(),
        }

    # Print review statistics
    print(f"Review issues: {len(review.issues)}")
    print(f"Needs more research: {review.needs_more_research}")
    print(f"Review tokens: {tokens}")

    # Build the current research round record
    record = {
        "round": state["research_round"],
        "analysis": state["analysis"],
        "evidence_ids": state["evidence_ids"],
        "cited_ids": state["cited_ids"],
        "metrics": state["metrics"],
        "review": review.model_dump(),
        "review_tokens": tokens,
    }

    # Update workflow state
    return {
        "stage": "reviewed",
        "review_feedback": review.review_feedback,
        "review_issues": review.issues,
        "needs_more_research": review.needs_more_research,
        "search_queries": review.search_queries,
        "review_tokens": tokens,
        "round_history": [
            *state.get("round_history", []),
            record,
        ],
    }

def report_node(state: ResearchState) -> dict:
    print("\nRunning report node...")

    # Use the latest analysis
    report = state["analysis"]

    # Preserve unresolved research issues
    if state["needs_more_research"]:
        report += "\n\n## The following evidence issues remain unresolved\n"

        report += "\n".join(
            f"- {issue}"
            for issue in state["review_issues"]
        )

    return {
        "report": report,
        "stage": "drafted",
    }

def route_after_analysis(
    state: ResearchState,
) -> Literal["review", "stop"]:

    # Continue to risk review
    if state["stage"] == "analyzed":
        return "review"

    # Stop on failure
    return "stop"

def route_after_review(
    state: ResearchState,
) -> Literal["analyze", "report", "stop"]:

    # Stop if the review failed
    if state["stage"] != "reviewed":
        return "stop"

    # Allow limited additional research
    if (
        state["needs_more_research"]
        and state["research_round"] < MAX_RESEARCH_ROUNDS
    ):
        print("Additional research requested.")

        return "analyze"

    # Record that the research limit was reached
    if state["needs_more_research"]:
        print("Maximum research rounds reached.")

    # Continue to report generation
    return "report"

# Create the workflow
workflow = StateGraph(ResearchState)

# Register workflow nodes
workflow.add_node("analyze", analyze_node)
workflow.add_node("review", review_node)
workflow.add_node("report", report_node)

# Define workflow entry point
workflow.add_edge(START, "analyze")

# Route after research analysis
workflow.add_conditional_edges(
    "analyze",
    route_after_analysis,
    {
        "review": "review",
        "stop": END,
    },
)

# Route after risk review
workflow.add_conditional_edges(
    "review",
    route_after_review,
    {
        "analyze": "analyze",
        "report": "report",
        "stop": END,
    },
)

# Define workflow exit point
workflow.add_edge("report", END)

# Compile the workflow
graph = workflow.compile()

if __name__ == "__main__":
    # Initialize research workflow state
    initial_state: ResearchState = {
        "task_id": "demo-001",
        "company": "Apple",
        "question": (
            "Based on the uploaded financial reports, "
            "analyze Apple's cash flow risks in 2024. "
            "Identify the causes, potential consequences "
            "and supporting evidence."
        ),
        "cutoff_date": date(2024, 12, 31),
        "stage": "created",
        "research_round": 0,
        "evidence_ids": [],
    }

    # Execute the workflow
    result = graph.invoke(initial_state)

    # Print workflow execution summary
    print("\n" + "=" * 50)
    print("Workflow Execution Summary")
    print("=" * 50)

    print(f"Task ID: {result['task_id']}")
    print(f"Company: {result['company']}")
    print(f"Stage: {result['stage']}")
    print(f"Research rounds: {result['research_round']}")

    # Print workflow result
    if result["stage"] == "failed":
        print("\nWorkflow failed:")
        print(result["error"])

    else:
        print("\nEvidence Summary")

        print(
            f"Retrieved evidence: "
            f"{len(result['evidence_ids'])}"
        )

        print(
            f"Cited evidence: "
            f"{len(result['cited_ids'])}"
        )

        print("\nRetrieved evidence IDs:")

        for chunk_id in result["evidence_ids"]:
            print(f"  - {chunk_id}")

        print("\nCited evidence IDs:")

        for chunk_id in result["cited_ids"]:
            print(f"  - {chunk_id}")

        print("\nExecution Metrics:")

        for key, value in result["metrics"].items():
            print(f"{key}: {value}")

        # Print risk review results
        print("\n" + "=" * 50)
        print("Risk Review Summary")
        print("=" * 50)

        print("Review feedback:")
        print(result["review_feedback"])

        print("\nReview issues:")

        for issue in result["review_issues"]:
            print(f"  - {issue}")

        print(
            "\nNeeds more research:",
            result["needs_more_research"],
        )

        print("Review tokens:", result["review_tokens"])

        # Print suggested search queries
        if result["needs_more_research"]:
            print("\nSuggested search queries:")

            for query in result["search_queries"]:
                print(f"  - {query}")

        # Print the report only when available
        if result["stage"] == "drafted":
            print("\nDraft Research Report:")
            print(result["report"])

        else:
            print("\nAdditional research is required.")