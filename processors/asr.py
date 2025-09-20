from pydoc import text
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from faster_whisper import WhisperModel


def _ffmpeg_extract_audio_from_video(
    input_video: str, 
    output_audio_path: str, 
) -> None:
    """
    Extracts audio from a video file using ffmpeg.
    
    """
    command = [
        'ffmpeg',
        '-i', str(input_video),
        '-vn',  # No video
        '-ar', '16000',  # Sample rate
        '-ac', '1',  # Mono channel
        str(output_audio_path)
    ]
    subprocess.run(command, check=True)


def _ffmpeg_extract_audio_stats_from_video(
    video_or_audio_path: str,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
) -> str:
    """
    Return overall audio stats text using ffmpeg astats (optionally for a time window).
    
    """
    trim_parts = []
    if start_s is not None: trim_parts.append(f"start={start_s}")
    if end_s is not None: trim_parts.append(f"end={end_s}")

    filter_chain = []
    if trim_parts:
        filter_chain.append("atrim=" + ":".join(trim_parts))
        filter_chain.append("asetpts=PTS-STARTPTS")
    filter_chain += [
        "astats=metadata=1:reset=1",
        "ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-",
        "ametadata=print:key=lavfi.astats.Overall.Peak_level:file=-",
    ]
    afilter = ",".join(filter_chain)

    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_or_audio_path),
        "-af", afilter, "-f", "null", "-"
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return (proc.stdout or "") + "\n" + (proc.stderr or "")



def extract_transcript_from_video(
    video_path: str,
    model_size: str = "small",
) -> List[Dict[str, Any]]:
    """Transcribe a video's audio using faster-whisper.

    Returns a list of {start, end, text} dicts (seconds).
    """
    video_path = str(Path(video_path))
    model = WhisperModel(model_size)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = str(Path(tmpdir) / "audio.wav")
        _ffmpeg_extract_audio_from_video(video_path, wav_path)

        segments, _ = model.transcribe(
            wav_path,
            vad_filter=True,
            beam_size=5,
        )

        results: List[Dict[str, Any]] = []
        for seg in segments:
            results.append(
                {
                    "start": float(seg.start),
                    "end": float(seg.end),
                    "text": seg.text.strip(),
                }
            )

    return results


def extract_audio_dbfs_stats_from_video(
    video_or_audio_path: str,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
) -> Dict[str, float]:
    """
    Return overall RMS/Peak (dBFS) for whole file or a [start_s, end_s] window.

    """
    text = _ffmpeg_extract_audio_stats_from_video(
        video_or_audio_path, start_s=start_s, end_s=end_s
    )

    rms_matches = re.findall(r"lavfi\.astats\.Overall\.RMS_level=([-+]?\d+(?:\.\d+)?)", text)
    peak_matches = re.findall(r"lavfi\.astats\.Overall\.Peak_level=([-+]?\d+(?:\.\d+)?)", text)

    stats: Dict[str, float] = {}
    if rms_matches:
        stats["overall_rms_db"] = float(rms_matches[-1])
    if peak_matches:
        stats["overall_peak_db"] = float(peak_matches[-1])
    return stats


def slice_transcript_by_scene(
    transcript_segments: List[Dict[str, Any]],
    scene_start_s: float,
    scene_end_s: float,
) -> str:
    """
    Concatenate transcript text overlapping a scene window.

    """
    parts: List[str] = []
    for item in transcript_segments:
        ts = float(item.get("start", 0.0))
        te = float(item.get("end", 0.0))
        if te <= scene_start_s:
            continue
        if ts >= scene_end_s:
            break

        text_val = str(item.get("text", "")).strip()
        if text_val:
            parts.append(text_val)
    return " ".join(parts).strip()


if __name__ == "__main__":
    transcript = extract_audio_dbfs_stats_from_video(r"/Users/zeevhananis/Desktop/test2.mov", 1, 5)
    print(transcript)


