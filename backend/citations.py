import re
from uuid import UUID

# Match citation markers in the research report
CITATION_PATTERN = re.compile(
    r"\[chunk:([^\]\r\n]*)\]"
)

def extract_citations(report: str) -> list[str]:
    # Extract all citation IDs
    citations = CITATION_PATTERN.findall(report)

    return citations

def is_valid_chunk_id(chunk_id: str) -> bool:
    # Validate the canonical UUID format
    try:
        parsed_id = UUID(chunk_id)

        return str(parsed_id) == chunk_id

    except ValueError:
        return False

def validate_citations(
    report: str,
    seen_chunk_ids: set[str],
) -> dict:
    # Extract citation IDs from the report
    citations = extract_citations(report)

    # Store validation results
    valid_citations = []
    invalid_format = []
    unknown_citations = []

    # Validate each citation
    for chunk_id in citations:
        # Check UUID format
        if not is_valid_chunk_id(chunk_id):
            invalid_format.append(chunk_id)
            continue

        # Check whether the evidence was retrieved
        if chunk_id not in seen_chunk_ids:
            unknown_citations.append(chunk_id)
            continue

        # Record valid citations
        valid_citations.append(chunk_id)

    # Detect incomplete citation markers
    remaining_text = CITATION_PATTERN.sub("", report)

    malformed_markers = remaining_text.count("[chunk:")

    # Check whether required citations are missing
    missing_citations = bool(seen_chunk_ids) and not citations

    # Determine the final validation result
    is_valid = (
        not invalid_format
        and not unknown_citations
        and not malformed_markers
        and not missing_citations
    )

    return {
        "is_valid": is_valid,
        "citation_count": len(citations),
        "valid_citations": valid_citations,
        "invalid_format": invalid_format,
        "unknown_citations": unknown_citations,
        "malformed_markers": malformed_markers,
        "missing_citations": missing_citations,
    }

if __name__ == "__main__":
    import json

    # Simulate retrieved evidence
    seen_chunk_ids = {
        "9251e5e4-c035-49ea-838c-a19db493c263",
        "9d967311-787a-4387-beee-1b0f59d007a3",
    }

    # Simulate a model-generated report
    report = """
    Operating cash flow declined in 2024.
    [chunk:9251e5e4-c035-49ea-838c-a19db493c263]

    Supply chain disruptions may increase costs.
    [chunk:9d967311-787a-4387-beee-1b0f59d007a3]

    This is an invalid citation.
    [chunk:fake-id]

    This is an abbreviated citation.
    [chunk:9251e5e4]

    This citation was never retrieved.
    [chunk:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee]

    This citation is incomplete.
    [chunk:12345
    """

    result = validate_citations(
        report=report,
        seen_chunk_ids=seen_chunk_ids,
    )

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=4,
        )
    )