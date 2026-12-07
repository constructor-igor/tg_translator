"""ffmpeg (из imageio-ffmpeg, с libass — как в ModiinBot): звук, вшивание субтитров, превью."""
import asyncio
import os
import re
from pathlib import Path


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
    """Белый текст с чёрной обводкой внизу. Размер шрифта под вертикальное/горизонтальное видео."""
    if not (width and height):
        width, height = await video_size(video)
    font_size = 11 if height > width else 16  # libass масштабирует стили к холсту 384x288
    style = (f"FontName=Arial,FontSize={font_size},PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
             f"BackColour=&H80000000,BorderStyle=1,Outline=1.2,Shadow=0.6,Bold=1,Alignment=2,MarginV=28,"
             f"MarginL=12,MarginR=12,WrapStyle=0")
    # относительное имя srt и cwd: фильтр subtitles не понимает пути Windows вида "C:\"
    await _run(ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(video.resolve()),
               "-vf", f"subtitles={srt.name}:charenc=UTF-8:force_style='{style}'",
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
