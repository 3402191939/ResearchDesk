from pathlib import Path

import yaml, re


# Define the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Define the skills directory
SKILLS_DIR = BASE_DIR / "skills"

def is_valid_skill_path(skill_path: Path) -> bool:
    # Resolve the absolute path
    resolved_path = skill_path.resolve()

    # Ensure the file is directly inside a skill directory
    return (
        resolved_path.parent.parent == SKILLS_DIR.resolve()
        and resolved_path.name == "SKILL.md"
        and resolved_path.is_file()
    )


def list_skills() -> list[dict]:
    skills = []

    # Scan all SKILL.md files
    for skill_path in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        if not is_valid_skill_path(skill_path):
            continue
        # Read the skill file
        content = skill_path.read_text(encoding="utf-8-sig")

        # Extract YAML front matter
        parts = content.split("---", 2)

        if len(parts) != 3 or parts[0].strip():
            continue

        # Parse YAML metadata
        metadata = yaml.safe_load(parts[1])

        if not isinstance(metadata, dict):
            continue

        # Extract skill name and description
        name = metadata.get("name")
        description = metadata.get("description")

        if not name or not description:
            continue

        # Append skill metadata
        skills.append({
            "name": name,
            "description": description,
        })

    return skills

def load_skill(name: str) -> dict:
    # Check whether the skill exists
    available_skills = list_skills()

    skill_names = {
        skill["name"] for skill in available_skills
    }

    if name not in skill_names:
        raise ValueError(f"Unknown skill: {name}")

    # Validate the skill name
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
        raise ValueError("Invalid skill name")

    # Build the skill file path
    skill_path = SKILLS_DIR / name / "SKILL.md"

    # Validate the file path
    if not is_valid_skill_path(skill_path):
        raise ValueError("Invalid skill file path")

    # Read the skill file
    content = skill_path.read_text(encoding="utf-8-sig")

    # Extract Markdown instructions
    parts = content.split("---", 2)

    if len(parts) != 3 or parts[0].strip():
        raise ValueError("Invalid skill file format")

    metadata = yaml.safe_load(parts[1])

    if not isinstance(metadata, dict) or metadata.get("name") != name:
        raise ValueError("Skill name mismatch")

    instructions = parts[2].strip()

    if not instructions:
        raise ValueError("Skill instructions are empty")

    return {
        "name": name,
        "instructions": instructions,
    }