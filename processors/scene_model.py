from __future__ import annotations

import logging

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from .asr import extract_transcript_from_video, slice_transcript_by_scene, extract_audio_dbfs_stats_from_video
from .video_segmentation import extract_keyframes_even, detect_video_segments

logger = logging.getLogger(__name__)


@dataclass
class Scene:
    video_path: str
    start_s: float
    end_s: float

    transcript_text: Optional[str] = None
    audio_stats: Optional[Dict[str, float]] = None
    # List of (timestamp_s, jpeg_bytes)
    keyframes: Optional[List[Tuple[float, bytes]]] = None

    def attach_transcript(self, transcript_segments: List[Dict[str, Any]]) -> None:
        self.transcript_text = slice_transcript_by_scene(
            transcript_segments, self.start_s, self.end_s
        )

    def attach_audio_stats(self) -> None:
        self.audio_stats = extract_audio_dbfs_stats_from_video(
            self.video_path, self.start_s, self.end_s
        )

    def attach_keyframes(self, num_frames: int = 5) -> None:
        self.keyframes = extract_keyframes_even(
            self.video_path, self.start_s, self.end_s, num_frames=num_frames
        )


def build_scenes(video_path: str) -> List[Scene]:
    """Create Scene objects and attach metadata.

    """
    scene_ranges: List[Tuple[float, float]] = detect_video_segments(video_path)
    transcript_segments = extract_transcript_from_video(video_path)
    scenes: List[Scene] = []
    for start_s, end_s in scene_ranges:
        sc = Scene(video_path=video_path, start_s=start_s, end_s=end_s)
        if transcript_segments is not None:
            sc.attach_transcript(transcript_segments)
        sc.attach_audio_stats()
        sc.attach_keyframes()
        scenes.append(sc)
    return scenes


if __name__ == "__main__":
    scense: List[Scene] = build_scenes(r"/Users/zeevhananis/Desktop/test2.mov")
    pass
