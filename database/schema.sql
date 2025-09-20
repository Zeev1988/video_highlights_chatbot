-- database/schema.sql
-- Postgres + pgvector schema and permissions for video highlights storage

CREATE DATABASE llm_highlighter;
CREATE USER llm_highlighter WITH PASSWORD 'llm_highlighter';
ALTER DATABASE llm_highlighter OWNER TO llm_highlighter;

-- Environment
SET TimeZone = 'UTC';

-- Extensions
CREATE EXTENSION IF NOT EXISTS vector;

-- Tables
CREATE TABLE IF NOT EXISTS videos (
  id UUID PRIMARY KEY,
  filename TEXT NOT NULL,
  content_hash TEXT NOT NULL UNIQUE,
  duration_seconds INT,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS highlights (
  id UUID PRIMARY KEY,
  video_id UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  ts_start_ms INT NOT NULL,
  ts_end_ms INT NOT NULL,
  title TEXT NOT NULL,
  user_text TEXT NOT NULL,
  description TEXT NOT NULL,
  embedding vector(768) NOT NULL,
  created_at TIMESTAMPTZ DEFAULT now()
);

-- Indexes aligned with usage
CREATE INDEX IF NOT EXISTS highlights_video_fk ON highlights (video_id);
CREATE INDEX IF NOT EXISTS highlights_time_idx ON highlights (video_id, ts_start_ms);

-- Prevent duplicate time ranges per video
CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_highlight_per_video
  ON highlights (video_id, ts_start_ms, ts_end_ms);
ALTER TABLE highlights
  ADD CONSTRAINT unique_highlight_per_video
  UNIQUE USING INDEX idx_unique_highlight_per_video;

-- Vector index (cosine distance)
DO $$ BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_indexes WHERE indexname = 'highlights_embedding_ivfflat_idx'
  ) THEN
    CREATE INDEX highlights_embedding_ivfflat_idx
    ON highlights USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
  END IF;
END $$;

-- Optional roles and permissions (adjust to your environment)
DO $$ BEGIN
  CREATE ROLE app_ro NOLOGIN;  -- read-only role
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
  CREATE ROLE app_rw NOLOGIN;  -- read-write role
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

-- Grant database & schema access (replace your_database if running in a different DB)
GRANT CONNECT ON DATABASE llm_highlighter TO llm_highlighter;
GRANT USAGE ON SCHEMA public TO llm_highlighter;

-- Table privileges
GRANT SELECT ON TABLE videos, highlights TO llm_highlighter;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE videos, highlights TO llm_highlighter;

-- Ensure future tables in public get the same privileges
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO llm_highlighter;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO llm_highlighter;


