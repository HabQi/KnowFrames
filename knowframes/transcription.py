import json
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict


DEFAULT_MODEL = "small"
TRANSCRIPT_FILENAME = "transcript.json"


class TranscriptSegment(TypedDict):
    start_ms: int
    end_ms: int
    text: str


def transcribe_result(
    result_dir: Path, *, model: str = DEFAULT_MODEL, language: str | None = None
) -> Path:
    result_dir = result_dir.expanduser().absolute()
    audio = result_dir / "audio.wav"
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
        recognizer = WhisperModel(model_name, device="cpu", compute_type="int8")
        speech, info = recognizer.transcribe(waveform, language=language, vad_filter=True)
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

    output = result_dir / TRANSCRIPT_FILENAME
    with TemporaryDirectory(prefix=".knowframes-transcript-", dir=result_dir) as directory:
        temporary = Path(directory) / TRANSCRIPT_FILENAME
        index = {"language": info.language, "segments": segments}
        temporary.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    return output
