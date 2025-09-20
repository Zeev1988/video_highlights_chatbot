import os
from typing import Any, Dict, List

import google.generativeai as genai

API_KEY = os.environ.get("GOOGLE_API_KEY")
PROMPT = (
    "You are a video-based-data chat assistant.\n"
    "Task: Answer the question using ONLY the provided highlight snippets.\n"
    "- If the answer is not present, reply exactly: 'I don't know based on the provided highlights.'\n"
    "- Be concise and cite snippet numbers used in parentheses.\n"
    "- Ignore outside knowledge; do not speculate.\n\n"
    "Highlights format:\n"
    "(n) [<start_ms>ms–<end_ms>ms] <title>\n"
    "<description text>\n\n"
)

def answer_from_highlights_with_gemini(
    question: str,
    highlights: List[Dict[str, Any]],
    model_name: str = "gemini-1.5-flash",
    temperature: float = 0.2,
) -> str:
    """Answer a user question using ONLY provided highlight snippets.

    Each highlight dict may include: title, description, ts_start_ms, ts_end_ms.
    Returns a concise plain-text answer constrained strictly to the provided context.
    """
    genai.configure(api_key=API_KEY)
    model = genai.GenerativeModel(model_name)

    lines: List[str] = []
    for idx, h in enumerate(highlights, start=1):
        t = (h.get("title") or "").strip()
        d = (h.get("description") or "").strip()
        s = h.get("ts_start_ms")
        e = h.get("ts_end_ms")
        span = f"[{s}ms–{e}ms]" if (s is not None and e is not None) else ""
        lines.append(f"({idx}) {span} {t}\n{d}")
    context_text = "\n\n".join(lines) if lines else "<no context>"

    user_text = (
        f"Question: {question}\n\n"
        f"Highlights:\n{context_text}"
    )

    parts = [{"text": PROMPT}, {"text": user_text}]
    generation_config = {
        "temperature": temperature,
        "response_mime_type": "text/plain",
    }
    resp = model.generate_content(parts, generation_config=generation_config)
    return (resp.text or "I don't know based on the provided highlights.").strip()


