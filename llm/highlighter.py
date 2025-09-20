import json
import os
from typing import Any, Dict, List, Optional

import google.generativeai as genai

from processors.scene_model import Scene


API_KEY = os.environ.get("GOOGLE_API_KEY")
PROMPT = (
        "You are a video scene summarizer.\n"
        "Guidelines:\n"
        "- Use ONLY evidence from keyframes/transcript/audio.\n"
        "- If an entity/sound is not clear, write 'unknown'.\n"
        "- Prefer exact quoted phrases for speech.\n"
        "- Keep description factual and concise.\n"
        "- Cite keyframe indices used and transcript char span.\n"
        "Output strict JSON only:\n"
        "Required JSON fields: {\n"
        "  \"start_s\": number,\n"
        "  \"end_s\": number,\n"
        "  \"title\": string,\n"
        "  \"description\": string,\n"
        "  \"visual_entities\": [{\"type\": string, \"text\": string, \"keyframes\": [int]}],\n"
        "  \"auditory_events\": [{\"type\": string, \"text\": string}],\n"
        "  \"confidence\": number,\n"
        "  \"citations\": {\"keyframes\": [int], \"transcript_chars\": [int, int]},\n"
        "  \"safety_flags\": [string]\n"
        "}\n"
        "Video information:\n"
)



def _build_prev_cues(
    prev_summaries: Optional[List[Dict[str, Any]]], 
    max_items: int = 3, 
    max_chars: int = 1200
) -> Optional[str]:
    """
    Build a short continuity context from prior scene summaries.

    Returns a single string or None if no prior summaries.
    """
    if not prev_summaries:
        return None
    lines: List[str] = []
    # Take the last max_items summaries
    for s in list(prev_summaries)[-max_items:]:
        title = (s.get("title") or "").strip()
        desc = (s.get("description") or "").strip()
        oneliner = (title + ": " + desc).strip()
        if len(oneliner) > 400:
            oneliner = oneliner[:400].rstrip() + "…"
        lines.append("- " + oneliner)
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "…"
    return text or None


def _build_scene_prompt(
    scene: Scene, 
    prev_cues: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Construct multimodal prompt parts for Gemini.

    Returns a list of parts suitable for `generate_content`.
    """
    text_parts: List[str] = []
    text_parts.append(f"Scene time: start={scene.start_s:.3f}s end={scene.end_s:.3f}s")

    if prev_cues:
        text_parts.append("Previous cues (for continuity only):\n" + prev_cues)

    if scene.audio_stats:
        rms = scene.audio_stats.get("overall_rms_db")
        peak = scene.audio_stats.get("overall_peak_db")
        text_parts.append(f"Audio cues: overall_rms_db={rms}, overall_peak_db={peak}")

    if scene.transcript_text:
        excerpt = scene.transcript_text.strip()
        text_parts.append("Transcript excerpt:\n" + excerpt)
    else:
        text_parts.append("Transcript excerpt: <none>")

    user_text = "\n".join(text_parts)
    parts: List[Dict[str, Any]] = [{"text": PROMPT}, {"text": user_text}]

    if scene.keyframes:
        for _, jpeg_bytes in scene.keyframes:
            parts.append({
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": jpeg_bytes,
                }
            })

    return parts


def summarize_scene_with_gemini(
    scene: Scene,
    model_name: str = "gemini-1.5-flash",
    temperature: float = 0.2,
    prev_summaries: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Summarize a scene with Gemini and return strict JSON as a dict.

    """
    genai.configure(api_key=API_KEY)
    model = genai.GenerativeModel(model_name)

    generation_config = {
        "temperature": temperature,
        "response_mime_type": "application/json",
    }

    prev_cues = _build_prev_cues(prev_summaries)
    parts = _build_scene_prompt(scene, prev_cues=prev_cues)
    resp = model.generate_content(parts, generation_config=generation_config)

    text = resp.text or "{}"
    try:
        data = json.loads(text)
        # Minimal validation
        for key in ["start_s", "end_s", "title", "description", "confidence"]:
            if key not in data:
                raise ValueError(f"Missing key: {key}")
        data["user_text"] = str(parts[1].get("text", ""))
        return data
    except Exception as exc:
        return {
            "start_s": scene.start_s,
            "end_s": scene.end_s,
            "title": "unknown",
            "description": f"Failed to parse JSON: {exc}",
            "visual_entities": [],
            "auditory_events": [],
            "confidence": 0.0,
            "user_text": str(parts[1].get("text", "")),
            "citations": {"keyframes": [], "transcript_chars": [0, 0]}
        }


 

