"""ffmpeg (из imageio-ffmpeg, с libass — как в ModiinBot): звук, вшивание субтитров, превью."""
import asyncio
import os
import re
from pathlib import Path

SRT_TIMING_RE = re.compile(
    r"(?m)^\s*(\d+):(\d{2}):(\d{2}),(\d{3})\s*-->\s*"
    r"(\d+):(\d{2}):(\d{2}),(\d{3})(?:\s+.*)?$")


def ffmpeg_exe() -> str:
    custom = os.getenv("FFMPEG")
    if custom:
        return custom
    import imageio_ffmpeg  # статический ffmpeg с libass, ставится через pip
    return imageio_ffmpeg.get_ffmpeg_exe()


async def _run(*args: str, cwd: Path | None = None) -> str:
    proc = await asyncio.create_subprocess_exec(*args, cwd=str(cwd) if cwd else None,
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg ошибка: {err.decode(errors='replace')[-800:]}")
    return out.decode(errors="replace") + err.decode(errors="replace")


def subtitle_enable_expression(srt: Path) -> str:
    content = srt.read_text(encoding="utf-8-sig")
    intervals = []
    for match in SRT_TIMING_RE.finditer(content):
        values = [int(value) for value in match.groups()]
        start = values[0] * 3600 + values[1] * 60 + values[2] + values[3] / 1000
        end = values[4] * 3600 + values[5] * 60 + values[6] + values[7] / 1000
        if end <= start:
            raise ValueError(f"Некорректный интервал субтитров: {match.group(0)}")
        if intervals and start <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end))
        else:
            intervals.append((start, end))
    if content.strip() and not intervals:
        raise ValueError(f"Не удалось прочитать тайминги SRT: {srt}")
    return "+".join(f"between(t\\,{start:.3f}\\,{end:.3f})" for start, end in intervals) or "0"


async def extract_audio(video: Path, out_mp3: Path) -> bool:
    """False, если в видео нет звуковой дорожки."""
    try:
        await _run(ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(video),
                   "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", str(out_mp3))
    except RuntimeError as e:
        if "does not contain any stream" in str(e) or "matches no streams" in str(e):
            return False
        raise
    return out_mp3.exists() and out_mp3.stat().st_size > 1000


async def video_size(video: Path) -> tuple[int, int]:
    try:
        await _run(ffmpeg_exe(), "-hide_banner", "-i", str(video))
        info = ""
    except RuntimeError as e:  # без выходного файла ffmpeg завершается с ошибкой, инфо в stderr
        info = str(e)
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", info)
    return (int(m.group(1)), int(m.group(2))) if m else (1080, 1920)


async def burn(video: Path, srt: Path, output: Path, width: int = 0, height: int = 0) -> Path:
    """Белые субтитры на полупрозрачной тёмной подложке. Размер шрифта под ориентацию видео."""
    if not (width and height):
        width, height = await video_size(video)
    font_size = 11 if height > width else 16  # libass масштабирует стили к холсту 384x288
    style = (f"FontName=Arial,FontSize={font_size},PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
             f"BackColour=&H80000000,BorderStyle=1,Outline=1.2,Shadow=0.6,Bold=1,Alignment=2,MarginV=28,"
             f"MarginL=12,MarginR=12,WrapStyle=0")
    box = (f"drawbox=x=iw*0.02:y=ih*0.72:w=iw*0.96:h=ih*0.22:"
           f"color=black@0.42:t=fill:enable='{subtitle_enable_expression(srt)}'")
    # относительное имя srt и cwd: фильтр subtitles не понимает пути Windows вида "C:\"
    await _run(ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(video.resolve()),
               "-vf", f"{box},subtitles={srt.name}:charenc=UTF-8:force_style='{style}'",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(output.resolve()),
               cwd=srt.parent)
    return output


async def make_thumb(video: Path, out_jpg: Path) -> Path | None:
    try:
        await _run(ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-ss", "1", "-i", str(video),
                   "-frames:v", "1", "-vf", "scale=320:-2", str(out_jpg))
    except RuntimeError:
        return None
    return out_jpg if out_jpg.exists() else None
