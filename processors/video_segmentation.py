import logging
from typing import List, Tuple

import cv2
from scenedetect import detect, ContentDetector


logger = logging.getLogger(__name__)


def detect_video_segments(
    video_path: str,
    min_segment_len_s: float = 0.5,
) -> List[Tuple[float, float]]:
    """Return video segments (start_s, end_s) using PySceneDetect."""
    logger.info(f"video_segments - video: {video_path}")
    scene_list = detect(video_path=video_path, detector=ContentDetector())

    segments: List[Tuple[float, float]] = []
    for (start_time, end_time) in scene_list:
        start_s = float(start_time.get_seconds())
        end_s = float(end_time.get_seconds())
        if end_s - start_s < min_segment_len_s:
            continue
        segments.append((start_s, end_s))

    return segments


def extract_keyframes_even(
    video_path: str,
    scene_start_s: float,
    scene_end_s: float,
    num_frames: int = 5,
) -> List[Tuple[float, bytes]]:
    """Extract evenly spaced JPEG keyframes within a segment window.

    Returns a list of (timestamp_s, jpeg_bytes).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if fps <= 0:
        cap.release()
        return []

    start_frame = int(scene_start_s * fps)
    end_frame = int(scene_end_s * fps)
    total = end_frame - start_frame

    if total <= 0:
        cap.release()
        logger.warning(f"extract_keyframes_even {scene_start_s}:{scene_end_s} total <= 0")
        return []

    indices: List[int] = []
    if total <= num_frames:
        indices = list(range(start_frame, end_frame))
    else:
        step = total // (num_frames + 1) 
        indices = [start_frame + step * i for i in range(1, num_frames + 1)]

    results: List[Tuple[float, bytes]] = []
    for fidx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            continue
        timestamp_s = fidx / fps
        results.append((timestamp_s, buf.tobytes()))

    cap.release()
    return results


