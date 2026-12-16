import json
import re
import sqlite3
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.process import BaseProcess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from time import monotonic, time_ns
from uuid import UUID, uuid4

from av.error import FFmpegError
from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from yt_dlp.utils import YoutubeDLError

from .analysis import (
    analyze_planned_chunk,
    load_analysis_plan,
    plan_analysis,
    read_chunk_notes,
    read_chunk_summary,
)
from .analysis_batch import run_batch
from .bilibili import download_bilibili, parse_bilibili_url
from .extraction import extract_into
from .job_store import AnalysisStatus, JobStore, TranscriptStatus, result_available
from .llm import RequestControl
from .model_settings import ModelSettings
from .transcription import DEFAULT_MODEL, TRANSCRIPT_FILENAME, TranscriptionDevice, transcribe_to_stage


WEB_TRANSCRIPTION_MODELS = (DEFAULT_MODEL, "large-v3", "large-v3-turbo")
MAX_TRANSCRIPT_HOTWORDS_LENGTH = 500


@dataclass
class _TranscriptRun:
    child: BaseProcess | None = None
    stopping: bool = False


def _plan_id(manifest: dict) -> str:
    return Path(manifest["chunks"][0]["input_path"]).parent.name


def _saved_run(job: sqlite3.Row, plan_id: str) -> dict | None:
    if not job["analysis_run"]:
        return None
    run = json.loads(job["analysis_run"])
    if run["plan_id"] != plan_id:
        return None
    if job["analysis_status"] in ("running", "stopping"):
        run["elapsed_ms"] = time_ns() // 1_000_000 - run["started_at"]
    else:
        run["running"] = []
    return run


def _analysis_entries(manifest: dict, chunk_id: str | None) -> list[dict]:
    return [
        entry for entry in manifest["chunks"]
        if not entry.get("skip_reason") and (chunk_id is None or entry["chunk_id"] == chunk_id)
    ]


def create_app(output_root: Path) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config.update(TRUSTED_HOSTS=["127.0.0.1"], MAX_CONTENT_LENGTH=4096)
    output_root = output_root.resolve()
    output_root.mkdir(exist_ok=True)
    jobs = JobStore(output_root)
    settings = ModelSettings(output_root)
    initialization = Lock()
    transcript_lock = Lock()
    analysis_lock = Lock()
    active_analyses: dict[UUID, RequestControl] = {}
    active_transcripts: dict[UUID, _TranscriptRun] = {}
    spawn = get_context("spawn")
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

    def process(job_id: UUID, url: str, ignore_bottom_percent: int) -> None:
        destination = output_root / str(job_id)
        try:
            with TemporaryDirectory(prefix=".knowframes-web-", dir=output_root) as directory:
                result = Path(directory) / "result"
                result.mkdir()
                source = result / "video.mp4"
                started = monotonic()
                download_bilibili(url, source, 720)
                download_ms = round((monotonic() - started) * 1000)
                jobs.update(job_id, "extracting")
                extract_into(source, result, ignore_bottom_percent=ignore_bottom_percent, download_ms=download_ms)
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

    def process_transcript(
        job_id: UUID, run: _TranscriptRun, device: TranscriptionDevice, model: str, hotwords: str | None
    ) -> None:
        directory = output_root / str(job_id)
        status: TranscriptStatus | None = None
        message = None
        try:
            with TemporaryDirectory(prefix=".knowframes-transcript-", dir=directory) as work:
                staged = Path(work) / TRANSCRIPT_FILENAME
                error_file = Path(work) / "error.txt"
                with transcript_lock:
                    if run.stopping:
                        return
                    child = spawn.Process(
                        target=transcribe_to_stage,
                        args=(directory / "audio.wav", staged, error_file, device),
                        kwargs={"model": model, "hotwords": hotwords},
                        name="knowframes-transcript",
                        daemon=True,
                    )
                    child.start()
                    run.child = child
                try:
                    child.join()
                finally:
                    with transcript_lock:
                        active_transcripts.pop(job_id)
                        if child.is_alive():
                            child.terminate()
                            child.join()
                        exit_code = child.exitcode
                        child.close()
                if run.stopping:
                    return
                if error_file.is_file():
                    raise RuntimeError(error_file.read_text(encoding="utf-8"))
                if exit_code != 0:
                    raise RuntimeError("音轨转写进程异常退出，请查看服务终端。")
                staged.replace(directory / TRANSCRIPT_FILENAME)
        except (OSError, RuntimeError, ValueError) as error:
            status, message = "failed", str(error)
        except Exception:
            app.logger.exception("任务 %s 的音轨转写出错", job_id)
            status, message = "failed", "音轨转写失败，请查看服务终端。"
        finally:
            with transcript_lock:
                active_transcripts.pop(job_id, None)
                if run.stopping:
                    jobs.update_transcript(job_id, "stopped")
                else:
                    jobs.update_transcript(job_id, status, message)

    def process_analysis(job_id: UUID, run: dict | None, control: RequestControl) -> None:
        directory = output_root / str(job_id)
        status: AnalysisStatus = "completed"
        message = None
        try:
            if run is None:
                plan_analysis(directory)
            else:
                manifest = load_analysis_plan(directory)
                if manifest is None or _plan_id(manifest) != run["plan_id"]:
                    raise ValueError("分析计划已变更，请刷新后重新选择。")
                selected = set(run["selected"])
                entries = [entry for entry in manifest["chunks"] if entry["chunk_id"] in selected]
                run_batch(
                    directory, manifest, entries, settings.model(), control, run,
                    lambda state: jobs.save_analysis_run(job_id, state),
                )
                failed = len(run["failed"])
                if failed:
                    status = "failed"
                    message = f"本次有 {failed} 个片段失败，可查看原因后重试。"
        except (FFmpegError, OSError, RuntimeError, ValueError) as error:
            status, message = "failed", str(error)
        except Exception:
            app.logger.exception("任务 %s 的图文分析出错", job_id)
            status, message = "failed", "图文分析失败，请查看服务终端。"
        finally:
            with analysis_lock:
                active_analyses.pop(job_id, None)
                if control.stopped.is_set():
                    status, message = "stopped", None
                jobs.update_analysis(job_id, status, message)

    @app.get("/")
    def viewer():
        return send_file(Path(__file__).with_name("viewer.html"))

    @app.route("/api/settings/model", methods=["GET", "PUT", "DELETE"])
    def model_settings():
        if request.method in {"PUT", "DELETE"} and request.headers.get("Sec-Fetch-Site") not in (None, "same-origin"):
            return jsonify(error="请在 KnowFrames 页面修改模型配置。"), 403

        try:
            if request.method == "PUT":
                payload = request.get_json(silent=True)
                fields = ("base_url", "model", "api_key")
                if not isinstance(payload, dict) or not all(isinstance(payload.get(field), str) for field in fields):
                    return jsonify(error="请提供 API 地址、模型名和 API Key 字段。"), 400
                result = settings.save(payload["base_url"], payload["model"], payload["api_key"])
            elif request.method == "DELETE":
                result = settings.clear()
            else:
                result = settings.public_settings()
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except OSError:
            app.logger.exception("无法访问本地模型配置")
            return jsonify(error="无法访问本地模型配置。请确认服务使用同一个 Windows 账户运行。"), 500
        return jsonify(result), 200, {"Cache-Control": "no-store"}

    @app.get("/api/jobs")
    def list_jobs():
        return jsonify(jobs=[{**dict(job), "can_delete": bool(job["can_delete"])} for job in jobs.list()])

    @app.post("/api/jobs")
    def start_job():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("url"), str):
            return jsonify(error="请输入 B 站完整视频链接或 BV 号。"), 400
        ignore_bottom_percent = payload.get("ignore_bottom_percent", 0)
        if type(ignore_bottom_percent) is not int or not 0 <= ignore_bottom_percent < 100:
            return jsonify(error="底部屏蔽百分比须为 0 到 99 的整数。"), 400
        try:
            url, part = parse_bilibili_url(payload["url"])
        except ValueError as error:
            return jsonify(error=str(error)), 400

        job_id = uuid4()
        source_url = f"{url}?p={part}"
        if not jobs.start(job_id, source_url, url.rsplit("/", 1)[-1], part):
            return jsonify(error="已有任务正在处理，请等它完成后再提交。"), 409
        try:
            Thread(target=process, args=(job_id, source_url, ignore_bottom_percent), name="knowframes-web-job").start()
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
        result.pop("analysis_run")
        result["can_delete"] = bool(job["can_delete"])
        directory = output_root / str(job_id)
        result["result_available"] = job["status"] == "completed" and result_available(directory)
        result["failed_stage"] = job["last_stage"] if job["status"] == "failed" else None
        result["transcript_available"] = result["result_available"] and (directory / TRANSCRIPT_FILENAME).is_file()
        if job["transcript_status"] is None:
            result["transcript_status"] = "completed" if result["transcript_available"] else "not_started"
        return jsonify(result)

    @app.delete("/api/jobs/<uuid:job_id>")
    def delete_job(job_id: UUID):
        if request.headers.get("Sec-Fetch-Site") not in (None, "same-origin"):
            return jsonify(error="请在 KnowFrames 页面删除任务。"), 403
        try:
            status = jobs.delete(job_id)
        except OSError:
            app.logger.exception("无法删除任务 %s 的结果文件", job_id)
            return jsonify(error="无法删除任务文件。请关闭正在使用这些文件的页面或程序后重试。"), 500
        if status == "missing":
            return jsonify(error="找不到此任务。"), 404
        if status == "busy":
            return jsonify(error="此任务正在处理。请等任务结束后再删除。"), 409
        return "", 204

    @app.post("/api/jobs/<uuid:job_id>/transcript")
    def start_transcript(job_id: UUID):
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            abort(403)
        payload = request.get_json(silent=True) if request.is_json else {}
        if not isinstance(payload, dict) or payload.get("device", "cpu") not in ("cpu", "cuda"):
            return jsonify(error="转写设备须选择 CPU 或 CUDA GPU。"), 400
        device: TranscriptionDevice = "cuda" if payload.get("device") == "cuda" else "cpu"
        model = payload.get("model", DEFAULT_MODEL)
        if not isinstance(model, str) or model not in WEB_TRANSCRIPTION_MODELS:
            return jsonify(error="请选择 small、large-v3 或 large-v3-turbo 转写模型。"), 400
        hotwords = payload.get("hotwords", "")
        if not isinstance(hotwords, str) or len(hotwords) > MAX_TRANSCRIPT_HOTWORDS_LENGTH:
            return jsonify(error=f"课程术语提示须为不超过 {MAX_TRANSCRIPT_HOTWORDS_LENGTH} 字符的文本。"), 400
        replace = payload.get("replace", False)
        if not isinstance(replace, bool):
            return jsonify(error="重新转写参数 replace 须为布尔值。"), 400
        hotwords = hotwords.strip()
        terms = (term.strip() for term in re.split(r"[,，、\r\n]+", hotwords))
        prompt = ", ".join(term for term in terms if term) or None
        with transcript_lock:
            status = jobs.start_transcript(job_id, device, model=model, hotwords=hotwords, replace=replace)
            if status == "missing":
                return jsonify(error="找不到此任务，请返回任务列表。"), 404
            if status == "unavailable":
                return jsonify(error="提取结果当前不可用，无法转写。"), 409
            if status == "exists":
                return jsonify(error="此任务已有转写结果。"), 409
            if status == "busy":
                return jsonify(error="已有任务正在处理，请等它完成后再转写。"), 409

            run = _TranscriptRun()
            active_transcripts[job_id] = run
            try:
                Thread(
                    target=process_transcript, args=(job_id, run, device, model, prompt),
                    name="knowframes-web-transcript",
                ).start()
            except RuntimeError:
                active_transcripts.pop(job_id)
                app.logger.exception("无法启动任务 %s 的音轨转写", job_id)
                jobs.update_transcript(job_id, "failed", "无法启动后台转写，请重试。")
        return jsonify(id=str(job_id)), 202

    @app.delete("/api/jobs/<uuid:job_id>/transcript")
    def stop_transcript(job_id: UUID):
        if request.headers.get("Sec-Fetch-Site") not in (None, "same-origin"):
            return jsonify(error="请在 KnowFrames 页面停止转写。"), 403
        with transcript_lock:
            run = active_transcripts.get(job_id)
            if run is None:
                if jobs.get(job_id) is None:
                    return jsonify(error="找不到此任务，请返回任务列表。"), 404
                return jsonify(error="此任务没有正在转写的音轨。"), 409
            if not run.stopping:
                if run.child is not None:
                    try:
                        run.child.terminate()
                    except OSError:
                        app.logger.exception("无法停止任务 %s 的音轨转写", job_id)
                        return jsonify(error="暂时无法停止转写，请重试。"), 500
                run.stopping = True
                jobs.update_transcript(job_id, "stopping")
        return jsonify(id=str(job_id)), 202

    @app.get("/api/jobs/<uuid:job_id>/analysis")
    def analysis_status(job_id: UUID):
        job = jobs.get(job_id)
        if job is None:
            return jsonify(error="找不到此任务。"), 404
        directory = output_root / str(job_id)
        available = (
            job["status"] == "completed"
            and job["transcript_status"] not in ("running", "stopping")
            and result_available(directory)
            and (directory / TRANSCRIPT_FILENAME).is_file()
        )
        result = {
            "available": available,
            "status": job["analysis_status"] or "not_started",
            "error": job["analysis_error"],
            "plan": None,
            "run": None,
        }
        try:
            manifest = load_analysis_plan(directory) if available else None
            if manifest is not None:
                result["run"] = _saved_run(job, _plan_id(manifest))
                chunks = []
                for entry in manifest["chunks"]:
                    chunks.append({
                        "chunk_id": entry["chunk_id"],
                        "target_range": entry["target_range"],
                        "skip_reason": entry.get("skip_reason"),
                        **read_chunk_summary(directory, entry),
                    })
                result["plan"] = {
                    "id": _plan_id(manifest), "planning_ms": manifest.get("planning_ms"), "chunks": chunks,
                }
        except (OSError, ValueError):
            result["error"] = "无法读取已有分析计划，请重新生成。"
        return jsonify(result)

    @app.get("/api/jobs/<uuid:job_id>/analysis/preview")
    def preview_analysis(job_id: UUID):
        job = jobs.get(job_id)
        if job is None:
            return jsonify(error="找不到此任务。"), 404
        directory = output_root / str(job_id)
        try:
            manifest = load_analysis_plan(directory)
            if manifest is None or _plan_id(manifest) != request.args.get("plan_id"):
                return jsonify(error="分析计划已更新，请刷新后重试。"), 409
            model = settings.model()
            entries = _analysis_entries(manifest, None)
            cached = sum(
                analyze_planned_chunk(directory, manifest, entry, model, preview=True).cached
                for entry in entries
            )
        except (OSError, ValueError) as error:
            return jsonify(error=str(error)), 409
        return jsonify(cached=cached, requests=len(entries) - cached, skipped=len(manifest["chunks"]) - len(entries))

    @app.post("/api/jobs/<uuid:job_id>/analysis")
    def start_analysis(job_id: UUID):
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            return jsonify(error="请在 KnowFrames 页面提交分析。"), 403
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or payload.get("action") not in ("plan", "chunk", "all", "retry"):
            return jsonify(error="请选择分段、分析片段、分析全片或重试失败片段。"), 400
        concurrency = payload.get("concurrency", 2)
        if type(concurrency) is not int or not 1 <= concurrency <= 4:
            return jsonify(error="并发数须为 1 到 4 的整数。"), 400
        action = payload["action"]
        plan_id = None
        chunk_id = None
        if action != "plan":
            plan_id = payload.get("plan_id")
            if not isinstance(plan_id, str) or not re.fullmatch(r"[0-9a-f]{64}", plan_id):
                return jsonify(error="请先获取分析计划 ID。"), 400
            if action == "chunk":
                chunk_id = payload.get("chunk_id")
                if not isinstance(chunk_id, str) or not re.fullmatch(r"c[0-9]{4,}", chunk_id):
                    return jsonify(error="请选择有效片段。"), 400

        with analysis_lock:
            run = None
            if plan_id is not None:
                job = jobs.get(job_id)
                if job is None:
                    return jsonify(error="找不到此任务。"), 404
                try:
                    manifest = load_analysis_plan(output_root / str(job_id))
                except (OSError, ValueError):
                    manifest = None
                if manifest is None or _plan_id(manifest) != plan_id:
                    return jsonify(error="分析计划不可用或已更新，请刷新后重新选择。"), 409
                previous = _saved_run(job, plan_id)
                failures = previous["failures"] if previous else {}
                entries = _analysis_entries(manifest, chunk_id)
                if action == "retry":
                    entries = [entry for entry in entries if entry["chunk_id"] in failures]
                if not entries:
                    return jsonify(error="没有可重试的失败片段。" if action == "retry" else "所选范围内没有可分析的片段。"), 409
                limit = min(concurrency, len(entries))
                run = {
                    "plan_id": plan_id, "action": action, "concurrency": limit, "limit": limit,
                    "selected": [entry["chunk_id"] for entry in entries],
                    "running": [], "generated": [], "cached": [], "failed": [], "failures": failures,
                    "tokens": 0, "reported": 0, "elapsed_ms": 0, "started_at": time_ns() // 1_000_000,
                }
            status = jobs.start_analysis(job_id, run)
            if status == "missing":
                return jsonify(error="找不到此任务。"), 404
            if status == "unavailable":
                return jsonify(error="请先完成视频提取和音轨转写。"), 409
            if status == "busy":
                return jsonify(error="已有任务正在处理，请等它完成后再提交。"), 409
            control = RequestControl()
            if run is not None:
                active_analyses[job_id] = control
            try:
                Thread(target=process_analysis, args=(job_id, run, control), name="knowframes-web-analysis").start()
            except RuntimeError:
                active_analyses.pop(job_id, None)
                app.logger.exception("无法启动后台分析 %s", job_id)
                jobs.update_analysis(job_id, "failed", "无法启动后台分析，请重试。")
        return jsonify(id=str(job_id)), 202

    @app.delete("/api/jobs/<uuid:job_id>/analysis")
    def stop_analysis(job_id: UUID):
        if request.headers.get("Sec-Fetch-Site") not in (None, "same-origin"):
            return jsonify(error="请在 KnowFrames 页面停止分析。"), 403
        with analysis_lock:
            control = active_analyses.get(job_id)
            if control is None:
                if jobs.get(job_id) is None:
                    return jsonify(error="找不到此任务。"), 404
                return jsonify(error="此任务没有正在进行的在线分析。"), 409
            if not control.stopped.is_set():
                jobs.update_analysis(job_id, "stopping")
                control.stopped.set()
        return jsonify(id=str(job_id)), 202

    @app.get("/api/jobs/<uuid:job_id>/analysis/chunks/<chunk_id>")
    def analysis_notes(job_id: UUID, chunk_id: str):
        job = jobs.get(job_id)
        if job is None or job["status"] != "completed":
            return jsonify(error="找不到已完成的任务。"), 404
        directory = output_root / str(job_id)
        try:
            manifest = load_analysis_plan(directory)
            if manifest is None or _plan_id(manifest) != request.args.get("plan_id"):
                return jsonify(error="分析计划不可用或已更新，请刷新后重新选择。"), 409
            entry = next((item for item in manifest["chunks"] if item["chunk_id"] == chunk_id), None)
            if entry is not None:
                return jsonify(read_chunk_notes(directory, manifest, entry))
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            return jsonify(error="无法读取片段笔记，请重新分析此片段。"), 409
        return jsonify(error="此片段暂无分析结果。"), 404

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
