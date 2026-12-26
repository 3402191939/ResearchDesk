from contextlib import contextmanager
from collections.abc import Iterator

from langgraph.checkpoint.postgres import PostgresSaver

from backend.database import engine


def get_checkpoint_database_url() -> str:
    # Convert the SQLAlchemy URL to a PostgreSQL connection URL
    url = engine.url.set(
        drivername="postgresql",
    )

    return url.render_as_string(
        hide_password=False,
    )


@contextmanager
def get_postgres_checkpointer() -> Iterator[PostgresSaver]:
    # Retrieve the PostgreSQL connection URL
    database_url = get_checkpoint_database_url()

    # Create and manage the checkpoint connection
    with PostgresSaver.from_conn_string(
        database_url
    ) as checkpointer:
        yield checkpointer


def setup_checkpoint_database() -> None:
    # Initialize checkpoint tables and run migrations
    with get_postgres_checkpointer() as checkpointer:
        checkpointer.setup()


if __name__ == "__main__":
    print("Initializing checkpoint database...")

    setup_checkpoint_database()

    print("Checkpoint database initialized successfully.")