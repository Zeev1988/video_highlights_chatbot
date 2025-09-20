import os
from typing import List 
import hashlib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

from database.repository import (
    create_session_factory,
    get_highlights_for_video,
    insert_highlights,
    insert_video,
    get_existing_video_id
)
from embeddings.compute import embed_texts
from processors.scene_model import build_scenes
from llm.highlighter import summarize_scene_with_gemini
from llm.chatbot import answer_from_highlights_with_gemini


st.set_page_config(page_title="Video Highlights Chat", layout="wide")
st.title("Video Highlights Chat")




def _topk_by_cosine(hs, query_vec, k: int = 3):
    """Return top-k Highlight objects by cosine similarity using sklearn.

    Handles embeddings stored as lists or numpy arrays and skips missing/empty ones.
    """
    embs = []
    for i, h in enumerate(hs):
        emb = getattr(h, "embedding", None)
        if emb is None:
            continue
        arr = np.asarray(emb, dtype=float)
        if arr.size == 0:
            continue
        embs.append((i, arr))
    if not embs:
        return []
    keep_idx, mats = zip(*embs)
    M = np.vstack([m.reshape(1, -1) for m in mats])
    q = np.asarray(query_vec, dtype=float).reshape(1, -1)
    sims = cosine_similarity(M, q).ravel()
    top = sims.argsort()[-k:][::-1]
    return [hs[keep_idx[i]] for i in top]


def _ensure_video_processed(filename: str, bytes_data: bytes) -> str:
    """Persist video if not processed; run pipeline and store highlights.

    Returns the video_id (UUID as string).
    """
    SessionFactory, _ = create_session_factory()
    with SessionFactory() as session:
        content_hash = hashlib.sha256(bytes_data).hexdigest()
        existing_video_id = get_existing_video_id(session, content_hash)
        if existing_video_id:
            return existing_video_id

        st.write(f"Processing {filename} with content hash {content_hash}")
        tmp_path = os.path.join("/tmp", filename)
        with open(tmp_path, "wb") as f:
            f.write(bytes_data)

        vid = insert_video(session, filename=filename, duration_seconds=None, content_hash=content_hash)
        scenes = build_scenes(tmp_path)
        summaries: List[dict] = []
        for sc in scenes:
            sm = summarize_scene_with_gemini(sc, prev_summaries=summaries)
            summaries.append(sm)

        descriptions = [s.get("description", "") for s in summaries]
        vectors = embed_texts(descriptions)

        rows = []
        for sc, sm, vec in zip(scenes, summaries, vectors):
            rows.append(
                [
                    int(sc.start_s * 1000),
                    int(sc.end_s * 1000),
                    sm.get("title", ""),
                    sm.get("description", ""),
                    sm.get("user_text", ""),
                    vec,
                ]
            )
        insert_highlights(session, video_id=vid, rows=rows)
        return str(vid)


uploaded = st.file_uploader("Upload a short video", type=["mp4", "mov", "m4v"]) 

if uploaded is not None:
    st.video(uploaded)
    if st.button("Process / Load Highlights"):
        with st.spinner("Processing… this can take few minutes"):
            video_id = _ensure_video_processed(uploaded.name, uploaded.getvalue())
            st.session_state["video_id"] = video_id
            st.success("Highlights ready.")

if "video_id" in st.session_state:
    st.subheader("Chat about this video")
    if "chat" not in st.session_state:
        st.session_state["chat"] = []  

    # Display conversation
    for role, text in st.session_state["chat"]:
        with st.chat_message(role):
            st.markdown(text)

    # Input
    prompt = st.chat_input("Ask a question about the video…")
    if prompt:
        st.session_state["chat"].append(("user", prompt))
        with st.chat_message("assistant"):
            # Embed query and retrieve top highlights
            vec = embed_texts([prompt])[0]
            SessionFactory, _ = create_session_factory()
            with SessionFactory() as session:
                hs = get_highlights_for_video(session, st.session_state["video_id"])
                picks = _topk_by_cosine(hs, vec, k=3)
                # Build lightweight dicts for LLM answer
                ctx = [
                    {
                        "title": h.title,
                        "description": h.description,
                        "ts_start_ms": h.ts_start_ms,
                        "ts_end_ms": h.ts_end_ms,
                    }
                    for h in picks
                ]
                answer = answer_from_highlights_with_gemini(prompt, ctx)
            st.markdown(answer)
            st.session_state["chat"].append(("assistant", answer))


