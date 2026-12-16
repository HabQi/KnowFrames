import ctypes
import json
import os
import wave
from contextlib import ExitStack
from pathlib import Path
from sysconfig import get_path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Literal, TypedDict


DEFAULT_MODEL = "small"
TRANSCRIPT_FILENAME = "transcript.json"
type TranscriptionDevice = Literal["cpu", "cuda"]


class TranscriptSegment(TypedDict):
    start_ms: int
    end_ms: int
    text: str


def transcribe_result(
    result_dir: Path, *, model: str = DEFAULT_MODEL, language: str | None = None
) -> Path:
    result_dir = result_dir.expanduser().absolute()
    index = _transcript_json(result_dir / "audio.wav", model=model, language=language)
    output = result_dir / TRANSCRIPT_FILENAME
    with TemporaryDirectory(prefix=".knowframes-transcript-", dir=result_dir) as directory:
        temporary = Path(directory) / TRANSCRIPT_FILENAME
        temporary.write_text(index, encoding="utf-8")
        temporary.replace(output)
    return output


def _load_windows_cuda(dlls: ExitStack) -> None:
    nvidia = Path(get_path("purelib")) / "nvidia"
    directories = sorted({str(path.parent) for path in nvidia.glob("*/bin/*.dll")})
    if not directories:
        return
    for directory in directories:
        dlls.enter_context(os.add_dll_directory(directory))
    # CTranslate2 also loads libraries by filename through the Windows loader.
    os.environ["PATH"] = os.pathsep.join([*directories, os.environ.get("PATH", "")])
    cudnn = nvidia / "cudnn" / "bin" / "cudnn64_9.dll"
    if cudnn.is_file():
        ctypes.WinDLL(str(cudnn))


def transcribe_to_stage(
    audio: Path, output: Path, error_file: Path, device: TranscriptionDevice, *, model: str, hotwords: str | None
) -> None:
    try:
        with ExitStack() as dlls:
            if device == "cuda" and os.name == "nt":
                _load_windows_cuda(dlls)
            output.write_text(_transcript_json(audio, model=model, device=device, hotwords=hotwords), encoding="utf-8")
    except (OSError, RuntimeError, ValueError) as error:
        message = str(error) or "音轨转写失败。"
        if device == "cuda":
            message = f"GPU 转写失败。{message} 可关闭 GPU 加速后重试。"
        error_file.write_text(message, encoding="utf-8")


def _transcript_json(
    audio: Path,
    *,
    model: str = DEFAULT_MODEL,
    language: str | None = None,
    device: TranscriptionDevice = "cpu",
    hotwords: str | None = None,
) -> str:
    started = monotonic()
    if not audio.is_file():
        raise FileNotFoundError(f"找不到待转写的音轨。{audio}")

    try:
        import numpy as np
        from faster_whisper import WhisperModel
    except ModuleNotFoundError as error:
        if error.name in {"faster_whisper", "numpy"}:
            raise RuntimeError("缺少转写依赖。请在项目目录安装 .[transcription] 后重试。") from error
        raise RuntimeError(f"无法加载转写依赖。{error}") from error
    except ImportError as error:
        raise RuntimeError(f"无法加载转写依赖。{error}") from error

    try:
        with wave.open(str(audio), "rb") as source:
            if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 16000):
                raise ValueError("转写需要 16 kHz 单声道 16 位 PCM 的 WAV。")
            waveform = np.frombuffer(
                source.readframes(source.getnframes()), dtype=np.int16
            ).astype(np.float32)
        waveform /= 32768.0
    except (wave.Error, EOFError, OSError, ValueError) as error:
        raise RuntimeError(f"无法读取音轨。{error}") from error

    model_path = Path(model).expanduser()
    model_name = str(model_path.absolute()) if model_path.is_dir() else model
    try:
        compute_type = "float16" if device == "cuda" else "int8"
        recognizer = WhisperModel(model_name, device=device, compute_type=compute_type)
        speech, info = recognizer.transcribe(waveform, language=language, vad_filter=True, hotwords=hotwords)
        recognized = list(speech) if info.duration_after_vad > 0 else []
    except Exception as error:
        raise RuntimeError(f"无法识别音轨。{error}") from error

    duration_ms = round(info.duration * 1000)
    segments: list[TranscriptSegment] = []
    for segment in recognized:
        text = segment.text.strip()
        start_ms = max(0, round(segment.start * 1000))
        end_ms = min(duration_ms, round(segment.end * 1000))
        if text and start_ms < end_ms:
            segments.append({"start_ms": start_ms, "end_ms": end_ms, "text": text})
    segments.sort(key=lambda segment: segment["start_ms"])

    index = {"language": info.language, "segments": segments, "elapsed_ms": round((monotonic() - started) * 1000)}
    return json.dumps(index, ensure_ascii=False, indent=2) + "\n"
