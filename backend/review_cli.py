import argparse
from datetime import date
from uuid import UUID
from langgraph.types import Command

from backend.workflow import open_review_graph
from backend.review_history import get_review_history

def main():
    # Configure command-line arguments
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=[
            "start",
            "show",
            "approve",
            "reject",
            "revise",
            "retry-report",
            "history"
        ],
    )

    parser.add_argument(
        "task_id",
        type=UUID,
    )

    # Accept optional human revision feedback
    parser.add_argument(
        "--feedback",
        type=str,
        default=None,
        help="Human feedback for report revision.",
    )

    args = parser.parse_args()

    # Build the workflow configuration
    task_id = str(args.task_id)

    config = {
        "configurable": {
            "thread_id": task_id,
        }
    }

    print("Task ID:", task_id)

    # Open the persistent workflow
    with open_review_graph() as app:
        # Retrieve the current workflow state
        snapshot = app.get_state(config)
        state = snapshot.values

        # Start a new research task
        if args.action == "start":
            if state:
                parser.error(
                    "Task already exists. Use show or a new ID."
                )

            app.invoke(
                {
                    "task_id": task_id,
                    "company": "Apple",
                    "question": (
                        "Analyze Apple's cash flow risks in 2024."
                    ),
                    "cutoff_date": date(2024, 12, 31),
                    "stage": "created",
                    "research_round": 0,
                    "evidence_ids": [],
                },
                config=config,
            )

        # Ensure the requested task exists
        elif not state or state.get("task_id") != task_id:
            parser.error("Task not found.")

        # Display report versions and review history
        elif args.action == "history":
            history = get_review_history(
                app,
                config,
            )

            print("\n" + "=" * 50)
            print("Report Version History")
            print("=" * 50)

            if not history:
                print("No review history available.")
                return

            for entry in history:
                print()
                print("Version:", entry["version"])
                print("Action:", entry["action"])
                print("Timestamp:", entry["timestamp"])

                if "report" in entry:
                    print(
                        "Report length:",
                        len(entry["report"]),
                    )

                if "feedback" in entry:
                    print(
                        "Feedback:",
                        entry["feedback"],
                    )
                print("-" * 50)
            return

        # Retry a failed report generation
        elif args.action == "retry-report":

            # Validate the failure type
            if (
                state.get("stage") != "failed"
                or state.get("error", {}).get("error_type")
                != "incomplete_report"
            ):
                parser.error(
                    "Task is not eligible for report retry."
                )

            # Ensure a previous checkpoint exists
            if not snapshot.parent_config:
                parser.error(
                    "Previous checkpoint not found."
                )

            # Retrieve the checkpoint before report generation
            previous = app.get_state(
                snapshot.parent_config
            )

            # Validate the recovery point
            if (
                previous.values.get("stage") not in ("reviewed", "revising")
                or previous.next != ("report",)
            ):
                parser.error(
                    "Invalid report recovery checkpoint."
                )

            print("Recovering previous checkpoint...")
            print(
                "Research rounds:",
                previous.values["research_round"],
            )
            print("Retrying report generation...")

            # Replay execution from the previous checkpoint
            app.invoke(
                None,
                config=previous.config,
            )

        # Process the human review decision
        elif args.action in ("approve", "reject", "revise"):
            # Ensure the task is waiting for human review
            if (
                state.get("stage") != "awaiting_review"
                or snapshot.next != ("human_review",)
                or not snapshot.interrupts
            ):
                parser.error(
                    "Task is not waiting for human review."
                )

            # Handle human revision requests
            if args.action == "revise":
                if state.get("revision_feedback"):
                    parser.error(
                        "Revision limit reached."
                    )

                if not args.feedback or not args.feedback.strip():
                    parser.error(
                        "Revision feedback is required."
                    )

                decision = {
                    "action": "revise",
                    "feedback": args.feedback.strip(),
                }

            else:
                decision = args.action

            # Resume the interrupted workflow
            app.invoke(
                Command(resume=decision),
                config=config,
            )

        # Retrieve the updated workflow state
        state = app.get_state(config).values

        # Print the current task stage
        print("Stage:", state["stage"])

        # Handle workflow failure
        if state["stage"] == "failed":
            raise SystemExit(
                state["error"]["message"]
            )

        # Display the research report
        if args.action in (
            "start",
            "show",
            "retry-report",
            "revise",
        ):
            print(
                state.get(
                    "report",
                    "No report available.",
                )
            )

            # Display unresolved review issues
            for issue in state.get("review_issues", []):
                print("Review issue:", issue)


if __name__ == "__main__":
    main()