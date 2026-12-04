import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

import av
from yt_dlp import YoutubeDL

from .ffmpeg import find_ffmpeg


_BV_PATTERN = r"BV[0-9A-Za-z]{10}"


def download_bilibili(url: str, output: Path, max_height: int) -> tuple[Path, int, int]:
    video_url, part = parse_bilibili_url(url)
    part_url = f"{video_url}?p={part}"

    output = output.expanduser().absolute()
    if output.suffix.lower() != ".mp4":
        raise ValueError(f"输出文件必须使用 .mp4 扩展名。{output}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"输出文件必须是新文件。{output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"输出文件的上一级目录不存在。{output.parent}")

    ffmpeg = find_ffmpeg()

    with TemporaryDirectory(prefix=".knowframes-", dir=output.parent) as work_dir:
        options = {
            "allowed_extractors": ["BiliBili"],
            "ffmpeg_location": ffmpeg,
            "format": f"bv*[height<={max_height}]+ba/b[height<={max_height}]",
            "format_sort": ["height", "vcodec:h264", "acodec:aac"],
            "format_sort_force": True,
            "merge_output_format": "mp4",
            "outtmpl": "video.%(ext)s",
            "paths": {"home": work_dir},
            "postprocessors": [{"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"}],
        }

        with YoutubeDL(options) as downloader:
            if part > 1:
                playlist = downloader.extract_info(video_url, download=False, process=False)
                if playlist is None:
                    raise RuntimeError("B 站未返回分 P 信息。")
                entries = playlist["entries"] if playlist.get("_type") == "playlist" else ()
                if not any(entry.get("url") == part_url for entry in entries):
                    raise ValueError(f"该视频没有分 P {part}。")

            info = downloader.extract_info(part_url, download=False, process=False)
            if info is None or info.get("_type", "video") != "video":
                raise ValueError("该链接未返回可单独下载的普通 B 站视频。")
            downloader.process_ie_result(info, download=True)

        staged_video = Path(work_dir) / "video.mp4"
        if not staged_video.is_file():
            raise RuntimeError("下载完成后未生成 MP4 文件。")
        with av.open(str(staged_video)) as container:
            if "mp4" not in container.format.name.split(","):
                raise ValueError("下载结果不是 MP4 文件。")
            if not container.streams.video or not container.streams.audio:
                raise ValueError("下载结果缺少视频流或音轨。")
            video = container.streams.video[0]
            width, height = video.width, video.height
            if height > max_height:
                raise ValueError(f"下载画质 {height}p 超过指定上限 {max_height}p。")

        staged_video.rename(output)

    return output, width, height


def parse_bilibili_url(url: str) -> tuple[str, int]:
    url = url.strip()
    if re.fullmatch(_BV_PATTERN, url):
        url = f"https://www.bilibili.com/video/{url}"

    parsed = urlsplit(url)
    video = re.fullmatch(rf"/video/({_BV_PATTERN})/?", parsed.path)
    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() not in {"www.bilibili.com", "bilibili.com"}
        or video is None
    ):
        raise ValueError("请输入 B 站完整视频链接或 BV 号。")

    parts = parse_qs(parsed.query, keep_blank_values=True).get("p", ["1"])
    if len(parts) != 1 or re.fullmatch(r"0*[1-9][0-9]*", parts[0]) is None:
        raise ValueError("链接的分 P 参数必须是一个正整数。")

    return f"https://www.bilibili.com/video/{video[1]}", int(parts[0])
