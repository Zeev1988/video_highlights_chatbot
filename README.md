# Video Highlights with LLM: Processing + Chat

1) A Python pipeline that processes videos into timestamped “highlights” using scene detection, ASR, and an LLM for descriptions, storing results in Postgres + pgvector.
2) An interactive Streamlit chat UI that answers questions about a selected video using only the stored highlights (RAG-like retrieval + LLM constrained to the highlights).

## Key design decisions

- Scenes vs. keyframes: Detect non-overlapping scene ranges (PySceneDetect), then sample 5 evenly spaced frames per scene purely to give the LLM visual context.
- ASR first: Extract speech with faster-whisper; transcripts are sliced per scene. This provides strong textual evidence to the LLM.
- Audio cues: Per-scene RMS/Peak (ffmpeg astats) help rank potentially “salient” moments and seed prompts (optional metadata).
- LLM prompts: Low temperature (deterministic), schema-like JSON for scene summaries; for chat - pass only the top-k highlight snippets and instruct the model to abstain if unknown.
- Storage: Postgres with pgvector; Save `title`, `description`, `user_text` (prompt text used), `embedding`, `ts_start_ms`, `ts_end_ms`, and `video_id`.
- Dedup videos: Compute a `content_hash` (SHA-256) for uploaded files and upsert videos by this hash to avoid duplicates.

## Project layout (selected)

- `processors/`
  - `video_segmentation.py` – detect video segments (scene ranges) + keyframes
  - `asr.py` – audio extraction, ASR, per-scene transcript & audio stats
  - `scene_model.py` – `Scene` dataclass + `build_scenes` convenience
- `llm/`
  - `highlighter.py` – per-scene summarization
  - `chatbot.py` – LLM QA from highlights only
- `database/`
  - `models.py`, `repository.py`, `schema.sql` – ORM models, helpers, SQL schema (pgvector)
- `embeddings/compute.py` – Gemini embeddings (`text-embedding-004`)
- `app.py` – Streamlit app: upload/process, then chat about a video

## How to run

### Prerequisites
- Postgres with pgvector; you can use `docker-compose.yml` or a local Postgres install.
- ffmpeg installed and on PATH.
- A Google AI Studio API key (`GOOGLE_API_KEY`) for Gemini.

### Option A: Conda
```bash
conda env create -f environment.yml
conda activate llm_highlighter
# (optional) ensure pip pins are up to date as well
python -m pip install -r requirements.txt
```

### Option B: venv (already used during development)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Database
Start Postgres (via Docker or local service) and apply schema:
```bash
psql "postgresql://llm_highlighter:llm_highlighter@127.0.0.1:5432/llm_highlighter" -f database/schema.sql
```

Set environment variables (example):
```bash
export DATABASE_URL="postgresql+psycopg2://llm_highlighter:llm_highlighter@127.0.0.1:5432/llm_highlighter"
export GOOGLE_API_KEY="<your_key>"
```

### Streamlit app
```bash
streamlit run app.py
```
Open the local URL shown by Streamlit.

## Usage

1) Upload a short video (30–90 seconds recommended).
   - If the SHA-256 `content_hash` already exists in DB, will reuse the existing `video_id`.
   - Otherwise, run: scene detect → ASR → LLM summaries → embeddings → insert highlights.
2) Chat section appears after processing. Type a question; the app embeds the query and retrieves the top-3 highlights by cosine similarity. The chatbot answers using only those snippets only.
