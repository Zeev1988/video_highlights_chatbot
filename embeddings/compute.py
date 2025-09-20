import os
from typing import Any, List, Sequence, Union

import google.generativeai as genai

API_KEY = os.environ.get("GOOGLE_API_KEY")
REQUIRED_DIM = 768


def embed_texts(
    texts: List[str],
    model: str = "text-embedding-004",
) -> List[List[float]]:
    genai.configure(api_key=API_KEY)
    resp = genai.embed_content(model=model, content=texts)

    # Single input response
    if isinstance(resp, dict) and "embedding" in resp:
        return resp["embedding"]

    raise RuntimeError("Unexpected embedding response structure")