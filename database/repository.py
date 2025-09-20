import os
import uuid
from typing import List, Sequence, Tuple, Optional, Union

from sqlalchemy import text, create_engine
from sqlalchemy.orm import Session, sessionmaker

from .models import Highlight, Video


def get_database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    # Default to local docker-compose credentials
    user = os.environ.get("POSTGRES_USER", "llm_highlighter")
    pwd = os.environ.get("POSTGRES_PASSWORD", "llm_highlighter")
    db = os.environ.get("POSTGRES_DB", "llm_highlighter")
    host = os.environ.get("POSTGRES_HOST", "127.0.0.1")
    port = os.environ.get("POSTGRES_PORT", "5432")
    return f"postgresql+psycopg2://{user}:{pwd}@{host}:{port}/{db}"


def create_session_factory():
    engine = create_engine(get_database_url(), future=True)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True), engine


def insert_video(
    session: Session,
    filename: str,
    duration_seconds: int | None,
    content_hash: Optional[str] = None,
) -> uuid.UUID:
    sql = text(
        """
      INSERT INTO videos (id, filename, duration_seconds, content_hash)
      VALUES (:id, :filename, :dur, :h)
      ON CONFLICT (content_hash)
      DO UPDATE SET duration_seconds = EXCLUDED.duration_seconds
      RETURNING id
    """
    )
    vid = uuid.uuid4()
    row = session.execute(
        sql, {"id": str(vid), "filename": filename, "dur": duration_seconds, "h": content_hash}
    ).fetchone()
    session.commit()
    return row[0]


def insert_highlights(
    session: Session,
    video_id: uuid.UUID,
    rows: Sequence[Tuple[int, int, str, str, str,List[float]]],
) -> None:
    for ts_start_ms, ts_end_ms, title, description, user_text, embedding in rows:
        h = Highlight(
            id=uuid.uuid4(),
            video_id=video_id,
            ts_start_ms=ts_start_ms,
            ts_end_ms=ts_end_ms,
            title=title,
            description=description,
            user_text=user_text,
            embedding=embedding
        )
        session.add(h)
    session.commit()


def search_highlights_by_embedding(
    session: Session,
    query_embedding: List[float],
    limit: int = 20,
) -> List[Highlight]:
    # Use cosine distance for semantic similarity
    sql = text(
        """
        SELECT * FROM highlights
        ORDER BY embedding <=> :q
        LIMIT :lim
        """
    )
    result = session.execute(sql, {"q": query_embedding, "lim": limit})
    rows = result.fetchall()
    highlights: List[Highlight] = []
    for row in rows:
        h = session.get(Highlight, row["id"])
        if h is not None:
            highlights.append(h)
    return highlights


def get_video_by_filename(session: Session, filename: str):
    return session.query(Video).filter(Video.filename == filename).one_or_none()


def get_highlights_for_video(
    session: Session, 
    video_id: Union[uuid.UUID, str]
) -> List[Highlight]:
    video_id = uuid.UUID(video_id)
    return session.query(Highlight).filter(Highlight.video_id == video_id).all()


def get_existing_video_id(session: Session, content_hash: str) -> Optional[str]:
    row = session.execute(
            text("SELECT id FROM videos WHERE content_hash = :h"),
            {"h": content_hash},
    ).fetchone()
    return str(row[0]) if row else None