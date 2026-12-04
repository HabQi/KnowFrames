import re
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from uuid import UUID, uuid4

from av.error import FFmpegError
from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from yt_dlp.utils import YoutubeDLError

from .bilibili import download_bilibili, parse_bilibili_url
from .extraction import extract_mp4
from .job_store import JobStore, result_available
from .transcription import TRANSCRIPT_FILENAME, transcribe_result


def create_app(output_root: Path) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config.update(TRUSTED_HOSTS=["127.0.0.1"], MAX_CONTENT_LENGTH=4096)
    output_root = output_root.resolve()
    output_root.mkdir(exist_ok=True)
    jobs = JobStore(output_root)
    initialization = Lock()
    initialized = False

    @app.before_request
    def restore_jobs() -> None:
        nonlocal initialized
        # Restore only after this process has obtained the listening socket.
        if not initialized:
            with initialization:
                if not initialized:
                    jobs.restore()
                    initialized = True

    def process(job_id: UUID, url: str) -> None:
        destination = output_root / str(job_id)
        try:
            with TemporaryDirectory(prefix=".knowframes-web-", dir=output_root) as directory:
                work = Path(directory)
                result = work / "result"
                with TemporaryDirectory(dir=work) as download_dir:
                    source = Path(download_dir) / "source.mp4"
                    download_bilibili(url, source, 720)
                    jobs.update(job_id, "extracting")
                    extract_mp4(source, result)
                result.rename(destination)
        except Exception as error:
            if result_available(destination):
                app.logger.exception("任务 %s 的结果已发布，但临时文件清理失败", job_id)
                jobs.update(job_id, "completed")
                return
            if isinstance(error, (FFmpegError, OSError, RuntimeError, ValueError, YoutubeDLError)):
                message = str(error) or "处理过程中发生错误。"
            else:
                app.logger.exception("处理任务 %s 时发生错误", job_id)
                message = "处理过程中发生错误，请查看服务终端。"
            jobs.update(job_id, "failed", message)
        else:
            jobs.update(job_id, "completed")

    def process_transcript(job_id: UUID) -> None:
        try:
            transcribe_result(output_root / str(job_id))
        except (OSError, RuntimeError, ValueError) as error:
            jobs.update_transcript(job_id, "failed", str(error))
        except Exception:
            app.logger.exception("任务 %s 的音轨转写出错", job_id)
            jobs.update_transcript(job_id, "failed", "音轨转写失败，请查看服务终端。")
        else:
            jobs.update_transcript(job_id, None)

    @app.get("/")
    def viewer():
        return send_file(Path(__file__).with_name("viewer.html"))

    @app.get("/api/jobs")
    def list_jobs():
        return jsonify(jobs=[dict(job) for job in jobs.list()])

    @app.post("/api/jobs")
    def start_job():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("url"), str):
            return jsonify(error="请输入 B 站完整视频链接或 BV 号。"), 400
        try:
            url, part = parse_bilibili_url(payload["url"])
        except ValueError as error:
            return jsonify(error=str(error)), 400

        job_id = uuid4()
        source_url = f"{url}?p={part}"
        if not jobs.start(job_id, source_url, url.rsplit("/", 1)[-1], part):
            return jsonify(error="已有任务正在处理，请等它完成后再提交。"), 409
        try:
            Thread(target=process, args=(job_id, source_url), name="knowframes-web-job").start()
        except RuntimeError:
            app.logger.exception("无法启动任务 %s", job_id)
            jobs.update(job_id, "failed", "无法启动后台任务，请重新提交链接。")
        return jsonify(id=str(job_id)), 202

    @app.get("/api/jobs/<uuid:job_id>")
    def job_status(job_id: UUID):
        job = jobs.get(job_id)
        if job is None:
            return jsonify(error="找不到此任务，请返回任务列表。"), 404
        result = dict(job)
        directory = output_root / str(job_id)
        result["result_available"] = job["status"] == "completed" and result_available(directory)
        result["failed_stage"] = job["last_stage"] if job["status"] == "failed" else None
        if (
            result["result_available"]
            and job["transcript_status"] != "running"
            and (directory / TRANSCRIPT_FILENAME).is_file()
        ):
            result["transcript_status"] = "completed"
            result["transcript_error"] = None
        elif job["transcript_status"] is None:
            result["transcript_status"] = "not_started"
        return jsonify(result)

    @app.post("/api/jobs/<uuid:job_id>/transcript")
    def start_transcript(job_id: UUID):
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            abort(403)
        status = jobs.start_transcript(job_id)
        if status == "missing":
            return jsonify(error="找不到此任务，请返回任务列表。"), 404
        if status == "unavailable":
            return jsonify(error="提取结果当前不可用，无法转写。"), 409
        if status == "exists":
            return jsonify(error="此任务已有转写结果。"), 409
        if status == "busy":
            return jsonify(error="已有任务正在处理，请等它完成后再转写。"), 409

        try:
            Thread(target=process_transcript, args=(job_id,), name="knowframes-web-transcript").start()
        except RuntimeError:
            app.logger.exception("无法启动任务 %s 的音轨转写", job_id)
            jobs.update_transcript(job_id, "failed", "无法启动后台转写，请重试。")
        return jsonify(id=str(job_id)), 202

    @app.get("/api/jobs/<uuid:job_id>/files/<path:name>")
    def job_file(job_id: UUID, name: str):
        if name not in {"video.mp4", "audio.wav", "keyframes.json", TRANSCRIPT_FILENAME} and not re.fullmatch(
            r"frames/[0-9]{6,}\.jpg", name
        ):
            abort(404)
        return send_from_directory(output_root / str(job_id), name, conditional=True)

    return app


def serve() -> None:
    app = create_app(Path("outputs"))
    app.run(host="127.0.0.1", port=8000, debug=False, use_reloader=False)
