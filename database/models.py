from datetime import datetime

from pgvector.sqlalchemy import Vector as VectorType
from sqlalchemy import Column, DateTime, ForeignKey, Integer, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import declarative_base, relationship


Base = declarative_base()

VECTOR_DIM = 768


class Video(Base):
    __tablename__ = "videos"

    id = Column(UUID(as_uuid=True), primary_key=True)
    filename = Column(Text, nullable=False)
    content_hash = Column(Text, nullable=False, unique=True, index=True)
    duration_seconds = Column(Integer)
    created_at = Column(DateTime, default=datetime.now)

    highlights = relationship("Highlight", back_populates="video", cascade="all, delete-orphan")


class Highlight(Base):
    __tablename__ = "highlights"

    id = Column(UUID(as_uuid=True), primary_key=True)
    video_id = Column(UUID(as_uuid=True), ForeignKey("videos.id", ondelete="CASCADE"), nullable=False)
    ts_start_ms = Column(Integer, nullable=False)
    ts_end_ms = Column(Integer, nullable=False)
    title = Column(Text, nullable=False)
    description = Column(Text, nullable=False)
    user_text = Column(Text, nullable=False)
    embedding = Column(VectorType(VECTOR_DIM), nullable=False)
    created_at = Column(DateTime, default=datetime.now)

    video = relationship("Video", back_populates="highlights")


