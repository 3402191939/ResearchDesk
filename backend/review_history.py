def get_review_history(app, config: dict) -> list[dict]:
    # Retrieve the latest checkpoint
    snapshot = app.get_state(config)

    records = []

    # Traverse the current checkpoint branch
    while snapshot.values:
        state = snapshot.values
        stage = state.get("stage")

        # Collect relevant review events
        if stage in (
            "drafted",
            "revising",
            "completed",
            "rejected",
        ):
            records.append(
                (
                    stage,
                    snapshot.created_at,
                    state,
                )
            )

        # Stop at the first checkpoint
        if not snapshot.parent_config:
            break

        # Retrieve the previous checkpoint
        snapshot = app.get_state(
            snapshot.parent_config
        )

    history = []
    version = 0

    # Map workflow stages to review actions
    actions = {
        "drafted": "draft",
        "revising": "revise",
        "completed": "approve",
        "rejected": "reject",
    }

    # Process events in chronological order
    for stage, timestamp, state in reversed(records):

        # Increment the report version
        if stage == "drafted":
            version += 1

        # Build the review history entry
        entry = {
            "version": version,
            "action": actions[stage],
            "timestamp": timestamp,
        }

        # Preserve the generated report
        if stage == "drafted":
            entry["report"] = state["report"]

        # Preserve human revision feedback
        elif stage == "revising":
            entry["feedback"] = state["revision_feedback"]

        history.append(entry)

    return history