from datetime import date, datetime
from uuid import uuid4

from sqlalchemy import Date, DateTime, String, Text, Boolean, func, ForeignKey, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase):
    pass

class ResearchTask(Base):
    __tablename__ = "research_tasks"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    company: Mapped[str] = mapped_column(String(100))

    question: Mapped[str] = mapped_column(Text)

    cutoff_date: Mapped[date] = mapped_column(Date)

    status: Mapped[str] = mapped_column(
        String(30),
        default="created",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    company: Mapped[str] = mapped_column(String(100))

    title: Mapped[str] = mapped_column(String(255))

    source: Mapped[str] = mapped_column(String(500))

    file_path: Mapped[str] = mapped_column(String(500))

    published_at: Mapped[date | None] = mapped_column(
        Date,
        nullable=True,
    )

    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    version: Mapped[str] = mapped_column(String(64))

    is_synthetic: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
    )

class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index"),
    )

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
    )

    chunk_index: Mapped[int] = mapped_column()

    start: Mapped[int] = mapped_column()

    end: Mapped[int] = mapped_column()

    text: Mapped[str] = mapped_column(Text)