import os
import sys
from datetime import date
from unittest.mock import patch
from uuid import UUID

from backend.review import ReviewResult
from backend.workflow import open_postgres_graph


def main():
    # Read command-line arguments
    action, raw_id = sys.argv[1:]

    # Build an independent test thread
    task_id = f"test-resume-{UUID(raw_id)}"

    config = {
        "configurable": {
            "thread_id": task_id,
        }
    }

    print("PID:", os.getpid())
    print("Task:", task_id)

    # Use real PostgreSQL with mocked model dependencies
    with (
        open_postgres_graph() as app,

        patch(
            "backend.workflow.execute_research_task"
        ) as analysis,

        patch(
            "backend.workflow.load_review_evidence",
            return_value=[],
        ),

        patch(
            "backend.workflow.run_review"
        ) as review,

        patch(
            "backend.report.load_review_evidence",
            return_value=[],
        ),

        patch(
            "backend.report.generate_report"
        ) as report,
    ):
        # Load the latest checkpoint
        snapshot = app.get_state(config)

        if action == "start":
            # Ensure this thread is unused
            assert not snapshot.values

            # Simulate research analysis
            analysis.return_value = {
                "status": "completed",
                "report": "Insufficient evidence.",
                "evidence_ids": [],
                "cited_ids": [],
                "metrics": {},
            }

            # Simulate risk review
            review.return_value = (
                ReviewResult(
                    review_feedback="Evidence gap acknowledged.",
                    issues=[],
                    needs_more_research=False,
                    search_queries=[],
                ),
                100,
            )

            # Start the research workflow
            app.invoke(
                {
                    "task_id": task_id,
                    "company": "Test Company",
                    "question": "Assess cash flow risks.",
                    "cutoff_date": date(2024, 12, 31),
                    "stage": "created",
                    "research_round": 0,
                    "evidence_ids": [],
                },
                config=config,
            )

            # Verify execution counts
            analysis.assert_called_once()
            review.assert_called_once()
            report.assert_not_called()

            # Verify the interruption point
            snapshot = app.get_state(config)

            assert snapshot.values["stage"] == "reviewed"
            assert snapshot.next == ("report",)

            print("Paused before report.")

        elif action == "resume":
            # Verify the persisted checkpoint
            assert snapshot.next == ("report",)
            assert snapshot.values["task_id"] == task_id

            assert (
                snapshot.values["cutoff_date"]
                == date(2024, 12, 31)
            )

            # Simulate report generation
            report.return_value = (
                "Insufficient evidence.",
                50,
                0.1,
            )

            # Resume the existing workflow
            result = app.invoke(
                None,
                config=config,
            )

            # Ensure completed nodes are not repeated
            analysis.assert_not_called()
            review.assert_not_called()
            report.assert_called_once()

            # Verify the final workflow state
            assert result["stage"] == "drafted"
            assert result["research_round"] == 1
            assert app.get_state(config).next == ()

            print("Cross-process recovery passed.")

        else:
            raise ValueError(
                "Expected start or resume."
            )


if __name__ == "__main__":
    main()