from uuid import uuid4

from backend.workflow import open_postgres_graph


def main():
    # Generate an independent task ID
    task_id = str(uuid4())

    # Configure the workflow thread
    config = {
        "configurable": {
            "thread_id": task_id,
        }
    }

    # Open the persistent workflow
    with open_postgres_graph() as app:
        # Retrieve the latest checkpoint
        snapshot = app.get_state(config)

        # Validate an unused workflow thread
        assert snapshot.values == {}
        assert snapshot.next == ()

        # Print checkpoint information
        print("\n" + "=" * 50)
        print("PostgreSQL Checkpointer Test")
        print("=" * 50)

        print("Task ID:", task_id)
        print("Current state:", snapshot.values)
        print("Next nodes:", snapshot.next)

        print("\nPostgreSQL checkpoint connection passed.")


if __name__ == "__main__":
    main()