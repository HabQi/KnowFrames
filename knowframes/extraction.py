import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import av

from .keyframes import extract_keyframes


def extract_mp4(
    source: Path,
    output: Path,
    *,
    ignore_bottom_percent: int = 0,
) -> Path:
    if not 0 <= ignore_bottom_percent < 100:
        raise ValueError("底部忽略比例须在 0 到 99 之间。")

    source = source.expanduser().absolute()
    output = output.expanduser().absolute()
    if source.suffix.lower() != ".mp4" or not source.is_file():
        raise ValueError(f"输入必须是本地 MP4 文件。{source}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"输出目录必须是新目录。{output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"输出目录的上一级目录不存在。{output.parent}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("找不到 FFmpeg，请将 ffmpeg.exe 所在目录加入 PATH。")

    with av.open(str(source)) as container:
        if not container.streams.video:
            raise ValueError("MP4 缺少视频流。")
        if not container.streams.audio:
            raise ValueError("MP4 缺少音轨。")

        with TemporaryDirectory(prefix=".knowframes-", dir=output.parent) as work_dir:
            staging = Path(work_dir) / "result"
            frames_dir = staging / "frames"
            frames_dir.mkdir(parents=True)

            with ThreadPoolExecutor(max_workers=2) as workers:
                audio_job = workers.submit(
                    _extract_audio, ffmpeg, source, staging / "audio.wav"
                )
                frames_job = workers.submit(
                    extract_keyframes,
                    container,
                    frames_dir,
                    ignore_bottom_percent=ignore_bottom_percent,
                )
                audio_job.result()
                keyframe_index = frames_job.result()

            index = json.dumps(keyframe_index, indent=2)
            (staging / "keyframes.json").write_text(index + "\n", encoding="utf-8")
            staging.rename(output)

    return output


def _extract_audio(ffmpeg: str, source: Path, output: Path) -> None:
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-copyts",
        "-start_at_zero",
        "-i", str(source),
        "-map", "0:a:0",
        "-af", "aresample=16000:async=1:first_pts=0",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(output),
    ]
    try:
        subprocess.run(
            command, check=True, capture_output=True, encoding="utf-8", errors="replace"
        )
    except subprocess.CalledProcessError as error:
        details = error.stderr.strip() or f"退出码 {error.returncode}"
        raise RuntimeError(f"FFmpeg 提取音轨失败。{details}") from error
