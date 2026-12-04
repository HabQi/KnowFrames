import os
import shutil
from pathlib import Path


def find_ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if executable is not None:
        return executable

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        executable_path = Path(local_app_data) / "KnowFrames/tools/ffmpeg/bin/ffmpeg.exe"
        if executable_path.is_file():
            return str(executable_path)

    raise FileNotFoundError("找不到 FFmpeg。请安装 FFmpeg，并将其 bin 目录加入 PATH。")
