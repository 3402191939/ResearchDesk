import argparse
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database import engine
from backend.exceptions import ResearchDeskError
from backend.memory import save_memory, delete_memory
from backend.models import ResearchMemory


def main():
    # Create the command-line parser
    parser = argparse.ArgumentParser()

    # Configure available commands
    commands = parser.add_subparsers(
        dest="action",
        required=True,
    )

    # Configure the save command
    save = commands.add_parser("save")

    save.add_argument(
        "task_id",
        type=UUID,
    )

    save.add_argument(
        "--version",
        type=int,
        required=True,
    )

    save.add_argument(
        "--content",
        required=True,
    )

    save.add_argument(
        "--evidence",
        type=UUID,
        nargs="+",
        required=True,
    )

    save.add_argument(
        "--confirm",
        action="store_true",
        required=True,
    )

    # Configure the list command
    show = commands.add_parser("list")

    show.add_argument(
        "task_id",
        type=UUID,
    )

        # Configure the delete command
    remove = commands.add_parser("delete")

    remove.add_argument(
        "task_id",
        type=UUID,
    )

    remove.add_argument(
        "memory_id",
        type=UUID,
    )

    remove.add_argument(
        "--confirm",
        action="store_true",
        required=True,
    )

    # Parse command-line arguments
    args = parser.parse_args()

    task_id = str(args.task_id)

    # Open a database session
    with Session(engine) as session:

        # Save a confirmed research memory
        if args.action == "save":
            try:
                with session.begin():
                    memory = save_memory(
                        session,
                        task_id=task_id,
                        report_version=args.version,
                        content=args.content,
                        evidence_ids=[
                            str(item)
                            for item in args.evidence
                        ],
                        confirmed=args.confirm,
                    )

                    memory_id = memory.id

            except (ValueError, ResearchDeskError) as exc:
                parser.error(str(exc))

            print("Saved memory:", memory_id)

            return
        # Delete a confirmed research memory
        if args.action == "delete":
            with session.begin():
                deleted = delete_memory(
                    session,
                    task_id=task_id,
                    memory_id=str(args.memory_id),
                    confirmed=args.confirm,
                )

            # Display deletion results
            if deleted:
                print(
                    "Memory deleted:",
                    args.memory_id,
                )
            else:
                print(
                    "No active memory matched "
                    "this task and memory ID."
                )

            return
        # Retrieve active research memories
        query = (
            select(ResearchMemory)
            .where(
                ResearchMemory.source_task_id == task_id,
                ResearchMemory.deleted_at.is_(None),
            )
            .order_by(
                ResearchMemory.confirmed_at.desc()
            )
        )

        memories = session.scalars(query).all()

        # Display memory records
        print("Active memories:", len(memories))

        for item in memories:
            print("Memory ID:", item.id)
            print("Company:", item.company)
            print("Version:", item.report_version)
            print("Synthetic:", item.is_synthetic)
            print("Content:", item.content)
            print("Evidence:", item.evidence_ids)


if __name__ == "__main__":
    main()