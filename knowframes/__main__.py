import argparse
import sys
from pathlib import Path

from av.error import FFmpegError
from yt_dlp.utils import YoutubeDLError

from .bilibili import download_bilibili
from .extraction import extract_mp4


def main() -> int:
    parser = argparse.ArgumentParser(prog="knowframes")
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="从本地 MP4 提取音轨和 PPT 页面关键帧")
    extract.add_argument("source", type=Path, metavar="INPUT", help="本地 MP4 路径")
    extract.add_argument(
        "--output", required=True, type=Path, metavar="DIR", help="要创建的输出目录"
    )
    extract.add_argument(
        "--ignore-bottom-percent",
        type=int,
        default=0,
        metavar="PERCENT",
        help="抽帧判断时忽略画面底部的百分比，默认 0",
    )

    download = commands.add_parser("download-bilibili", help="将 B 站视频的一个分 P 下载为 MP4")
    download.add_argument("url", metavar="URL", help="B 站 HTTPS BV 视频链接")
    download.add_argument(
        "--output", required=True, type=Path, metavar="MP4", help="要创建的 MP4 文件"
    )
    download.add_argument(
        "--quality", type=int, choices=(360, 720), default=720, help="画质上限，默认 720p"
    )
    args = parser.parse_args()

    try:
        if args.command == "extract":
            action = "提取"
            output = extract_mp4(
                args.source,
                args.output,
                ignore_bottom_percent=args.ignore_bottom_percent,
            )
            message = f"提取完成，结果已保存到 {output}"
        else:
            action = "下载"
            output, width, height = download_bilibili(args.url, args.output, args.quality)
            message = f"下载完成，实际分辨率 {width}×{height}，文件已保存到 {output}"
    except (FFmpegError, OSError, RuntimeError, ValueError, YoutubeDLError) as error:
        print(f"{action}失败。{error}", file=sys.stderr)
        return 1

    print(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
