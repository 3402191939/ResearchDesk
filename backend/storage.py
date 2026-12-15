from pathlib import Path
from uuid import uuid4
import hashlib

# Define the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Define the upload directory
UPLOAD_DIR = BASE_DIR / "data" / "uploads"

# Create the directory if it does not exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def save_document(content: bytes, extension: str):
    # Validate the file extension
    if extension not in {".md", ".txt"}:
        raise ValueError("Unsupported file extension")

    # Generate a unique document ID
    document_id = str(uuid4())

    # Generate the file path
    filename = f"{document_id}{extension}"
    file_path = UPLOAD_DIR / filename

    # Calculate the SHA-256 hash
    version = hashlib.sha256(content).hexdigest()

    # Save the original file
    file_path.write_bytes(content)

    return {
        "id": document_id,
        "file_path": file_path.relative_to(BASE_DIR).as_posix(),
        "version": version,
    }

def delete_document_file(file_path: str) -> None:
    # Resolve the absolute file path
    target_path = (BASE_DIR / file_path).resolve()

    # Ensure the file is inside the upload directory
    if target_path.parent != UPLOAD_DIR.resolve():
        raise ValueError("Invalid document file path")

    # Delete the file if it exists
    target_path.unlink(missing_ok=True)