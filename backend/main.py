import logging
from fastapi import FastAPI
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from fastapi import Query, File, Form, UploadFile
from sqlalchemy import select
from datetime import date
from pathlib import Path

from backend.database import engine
from backend.models import ResearchTask, Document, DocumentChunk
from backend.chunking import split_text
from backend.schemas import (
    ResearchTaskCreate,
    ResearchTaskResponse,
    DocumentResponse,
    EvidenceSearchRequest,
    EvidenceResponse,
)
from backend.storage import save_document, delete_document_file
from backend.retrieval import retrieve_evidence
from starlette.concurrency import run_in_threadpool

app = FastAPI(title="ResearchDesk")


@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/health/db")
def database_health():
    try:
        with engine.connect() as connection:
            result = connection.execute(
                text("SELECT 1")
            ).scalar_one()

    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="connection or query failed",
        ) from None

    return {
        "status": "ok",
        "database": "connected",
        "result": result,
    }

@app.post(
    "/tasks",
    response_model=ResearchTaskResponse,
    status_code=201,
)
def create_task(data: ResearchTaskCreate):
    task = ResearchTask(
        company=data.company,
        question=data.question,
        cutoff_date=data.cutoff_date,
    )

    try:
        with Session(engine) as session:
            session.add(task)
            session.commit()
            session.refresh(task)

            return task

    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Save research task failed",
        ) from None

@app.get(
    "/tasks/{task_id}",
    response_model=ResearchTaskResponse,
)
def get_task(task_id: str):
    try:
        with Session(engine) as session:
            task = session.get(ResearchTask, task_id)

            if task is None:
                raise HTTPException(
                    status_code=404,
                    detail="Research task not found",
                )

            return task

    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Failed to query research task",
        ) from None

@app.get(
    "/tasks",
    response_model=list[ResearchTaskResponse],
)
def list_tasks(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    statement = (
        select(ResearchTask)
        .order_by(
            ResearchTask.created_at.desc(),
            ResearchTask.id.desc(),
        )
        .limit(limit)
        .offset(offset)
    )

    try:
        with Session(engine) as session:
            tasks = session.scalars(statement).all()
            return tasks

    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Failed to query research tasks",
        ) from None

def save_document_metadata(
    saved_file: dict,
    document_text: str,
    company: str,
    title: str,
    source: str,
    published_at: date | None,
    is_synthetic: bool,
):
    document = Document(
        id=saved_file["id"],
        company=company,
        title=title,
        source=source,
        file_path=saved_file["file_path"],
        published_at=published_at,
        version=saved_file["version"],
        is_synthetic=is_synthetic,
    )

    # Split the document into chunks
    chunks = split_text(document_text)

    # Create document chunk objects
    document_chunks = []

    for index, chunk in enumerate(chunks):
        document_chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=index,
            start=chunk["start"],
            end=chunk["end"],
            text=chunk["text"],
        )
        document_chunks.append(document_chunk)

    with Session(engine) as session:
        try:
            # Insert document metadata
            session.add(document)
            session.flush()

            # Insert document chunks
            session.add_all(document_chunks)
            session.flush()

        except SQLAlchemyError:
            session.rollback()
            # Clean up the original file
            try:
                delete_document_file(saved_file["file_path"])
            except (OSError, ValueError):
                logging.exception("Failed to delete document file")
            raise

        session.commit()
        session.refresh(document)
        return document

@app.post("/documents/upload",
        response_model=DocumentResponse,
        status_code=201,
        )
async def upload_document(
    company: str = Form(...),
    title: str = Form(...),
    source: str = Form(...),
    published_at: date | None = Form(None),
    is_synthetic: bool = Form(...),
    file: UploadFile = File(...),
):
    # Check file extension
    extension = Path(file.filename or "").suffix.lower()

    if extension not in {".md", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Only Markdown and TXT files are supported",
        )

    # Check file size
    max_size = 1024 * 1024
    content = await file.read(max_size + 1)

    if len(content) > max_size:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds 1 MB",
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="File is empty",
        )

    # Validate text encoding
    try:
        document_text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="File must use UTF-8 encoding",
        ) from None

    try:
        saved_file = await run_in_threadpool(
            save_document,
            content,
            extension,
        )
    except OSError:
        raise HTTPException(
            status_code=500,
            detail="Failed to save document",
        ) from None

    try:
        document = await run_in_threadpool(
            save_document_metadata,
            saved_file,
            document_text,
            company,
            title,
            source,
            published_at,
            is_synthetic,
    )

    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Failed to save document metadata",
        ) from None

    return document

@app.post(
    "/evidence/search",
    response_model=list[EvidenceResponse],
)
def search_evidence(data: EvidenceSearchRequest):
    try:
        with Session(engine) as session:
            results = retrieve_evidence(
                session=session,
                company=data.company,
                query=data.query,
                cutoff_date=data.cutoff_date,
                top_k=data.top_k,
            )

            return results

    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Failed to retrieve evidence",
        ) from None