import argparse
from datetime import date
from uuid import UUID

from langgraph.types import Command

from backend.workflow import open_review_graph


def main():
    # Configure command-line arguments
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=["start", "show", "approve", "reject"],
    )

    parser.add_argument(
        "task_id",
        type=UUID,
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

        # Process the human review decision
        elif args.action in ("approve", "reject"):
            # Ensure the task is waiting for human review
            if (
                state.get("stage") != "awaiting_review"
                or snapshot.next != ("human_review",)
                or not snapshot.interrupts
            ):
                parser.error(
                    "Task is not waiting for human review."
                )

            # Resume the interrupted workflow
            app.invoke(
                Command(resume=args.action),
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
        if args.action in ("start", "show"):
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