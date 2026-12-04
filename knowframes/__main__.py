import argparse
import sys
from pathlib import Path

from av.error import FFmpegError
from yt_dlp.utils import YoutubeDLError

from .bilibili import download_bilibili
from .extraction import extract_mp4
from .transcription import DEFAULT_MODEL, transcribe_result


def main() -> int:
    parser = argparse.ArgumentParser(prog="knowframes")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve", help="启动本地网页，下载并提取 B 站视频")
    extract = commands.add_parser("extract", help="从本地 MP4 提取音轨和 PPT 页面关键帧")
    extract.add_argument("source", type=Path, metavar="INPUT", help="本地 MP4 路径")
    extract.add_argument(
        "--output", required=True, type=Path, metavar="DIR", help="要创建的输出目录，包含原视频副本"
    )
    extract.add_argument(
        "--ignore-bottom-percent",
        type=int,
        default=0,
        metavar="PERCENT",
        help="抽帧判断时忽略画面底部的百分比，默认 0",
    )

    transcribe = commands.add_parser("transcribe", help="转写提取结果中的音轨并保留播放时间")
    transcribe.add_argument("result", type=Path, metavar="DIR", help="包含 audio.wav 的提取结果目录")
    transcribe.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"模型名或本地模型目录，默认 {DEFAULT_MODEL}"
    )
    transcribe.add_argument("--language", help="语音语言代码，例如 zh，默认自动检测")

    download = commands.add_parser("download-bilibili", help="将 B 站视频的一个分 P 下载为 MP4")
    download.add_argument("url", metavar="URL_OR_BV", help="B 站 HTTPS 视频链接或 BV 号")
    download.add_argument(
        "--output", required=True, type=Path, metavar="MP4", help="要创建的 MP4 文件"
    )
    download.add_argument(
        "--quality", type=int, choices=(360, 720), default=720, help="画质上限，默认 720p"
    )
    args = parser.parse_args()

    try:
        if args.command == "serve":
            action = "启动网页服务"
            from .web import serve

            serve()
            return 0
        elif args.command == "extract":
            action = "提取"
            output = extract_mp4(
                args.source,
                args.output,
                ignore_bottom_percent=args.ignore_bottom_percent,
            )
            message = f"提取完成，结果已保存到 {output}"
        elif args.command == "transcribe":
            action = "转写"
            output = transcribe_result(args.result, model=args.model, language=args.language)
            message = f"转写完成，结果已保存到 {output}"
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
