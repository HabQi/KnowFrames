import os
import shutil
from pathlib import Path


def find_ffmpeg() -> str:
    project_executable = Path(__file__).resolve().parent.parent / "tools/ffmpeg/bin/ffmpeg.exe"
    if project_executable.is_file():
        return str(project_executable)

    executable = shutil.which("ffmpeg")
    if executable is not None:
        return executable

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        executable_path = Path(local_app_data) / "KnowFrames/tools/ffmpeg/bin/ffmpeg.exe"
        if executable_path.is_file():
            return str(executable_path)

    raise FileNotFoundError(
        f"找不到 FFmpeg。请将 ffmpeg.exe 和 ffprobe.exe 放到 {project_executable.parent}，"
        "或将 FFmpeg 的 bin 目录加入 PATH 后重启服务。"
    )
