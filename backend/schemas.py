from datetime import date, datetime
from pydantic import BaseModel, ConfigDict, Field


# The data user should provide when creating a new research task
class ResearchTaskCreate(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    company: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=3, max_length=2000)
    cutoff_date: date


# The data returned by the API after a research task is created successfully
class ResearchTaskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    company: str
    question: str
    cutoff_date: date
    status: str
    created_at: datetime

# The data returned by the API for a document
class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    company: str
    title: str
    source: str
    published_at: date | None
    imported_at: datetime
    version: str
    is_synthetic: bool

# Request model for evidence retrieval
class EvidenceSearchRequest(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    company: str = Field(min_length=1, max_length=100)

    query: str = Field(min_length=1, max_length=2000)

    cutoff_date: date

    top_k: int = Field(default=5, ge=1, le=20)

# Response model for a single piece of evidence
class EvidenceResponse(BaseModel):
    chunk_id: str
    document_id: str
    company: str
    title: str
    source: str
    published_at: date | None
    version: str
    is_synthetic: bool
    chunk_index: int
    start: int
    end: int
    text: str
    score: int