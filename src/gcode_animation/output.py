from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class VideoCodec:
    extension: str
    args: tuple[str, ...]


def codec_for_output(path: str, crf: int) -> VideoCodec:
    ext = os.path.splitext(path)[1].lower()
    if ext in {".mp4", ".mov", ".mkv"}:
        extra = ("-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
                 "-pix_fmt", "yuv420p")
        if ext in {".mp4", ".mov"}:
            extra += ("-movflags", "+faststart")
        return VideoCodec(ext, extra)
    if ext == ".webm":
        return VideoCodec(ext, ("-c:v", "libvpx-vp9", "-crf", str(crf),
                                "-b:v", "0", "-pix_fmt", "yuv420p",
                                "-row-mt", "1"))
    raise ValueError(
        f"unsupported video extension '{ext or '<none>'}'; use .mp4, .mov, .mkv, or .webm"
    )


def open_ffmpeg(path: str, width: int, height: int, fps: int, crf: int) -> subprocess.Popen:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg was not found on PATH")
    codec = codec_for_output(path, crf)
    command = [
        exe, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-", "-an", *codec.args, path,
    ]
    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def finish_ffmpeg(process: subprocess.Popen, path: str) -> None:
    if process.stdin and not process.stdin.closed:
        process.stdin.close()
    stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
    return_code = process.wait()
    if return_code != 0:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
        raise RuntimeError(f"ffmpeg failed with exit code {return_code}: {stderr.strip()}")
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise RuntimeError("ffmpeg reported success but produced no output file")
