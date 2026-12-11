import ctypes
import json
import os
from base64 import b64decode, b64encode
from ctypes import wintypes
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TypedDict

from .llm import DEFAULT_BASE_URL, ChatModel, normalize_base_url


class _SavedSettings(TypedDict):
    base_url: str
    model: str
    protected_key: str


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _crypt_key(data: bytes, *, decrypt: bool = False) -> bytes:
    if os.name != "nt":
        raise OSError("网页保存 API Key 需要 Windows。")

    buffer = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = _DataBlob(len(data), buffer)
    target = _DataBlob()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    convert = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    convert.argtypes = (
        ctypes.POINTER(_DataBlob), ctypes.c_void_p, ctypes.POINTER(_DataBlob),
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_DataBlob),
    )
    convert.restype = wintypes.BOOL
    local_free = ctypes.WinDLL("kernel32").LocalFree
    local_free.argtypes = (ctypes.c_void_p,)
    local_free.restype = ctypes.c_void_p

    CRYPTPROTECT_UI_FORBIDDEN = 0x1
    if not convert(ctypes.byref(source), None, None, None, None, CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(target)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(target.pbData, target.cbData)
    finally:
        if decrypt:
            ctypes.memset(target.pbData, 0, target.cbData)
        local_free(target.pbData)


class ModelSettings:
    def __init__(self, output_root: Path) -> None:
        self.path = output_root / "model-settings.json"
        self._write_lock = Lock()

    def _read(self) -> _SavedSettings | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except ValueError:
            raise ValueError("本地模型配置无法读取，请重新填写 API Key、模型名和地址后保存。") from None
        if not isinstance(data, dict) or not all(isinstance(data.get(field), str) for field in _SavedSettings.__required_keys__):
            raise ValueError("本地模型配置无法读取，请重新填写 API Key、模型名和地址后保存。")
        return data

    def public_settings(self) -> dict:
        saved = self._read()
        if saved is not None:
            return {"base_url": saved["base_url"], "model": saved["model"], "key_source": "local"}
        has_env_key = bool(os.environ.get("KNOWFRAMES_API_KEY", "").strip())
        try:
            base_url = normalize_base_url(os.environ.get("KNOWFRAMES_BASE_URL", DEFAULT_BASE_URL))
        except ValueError:
            base_url = DEFAULT_BASE_URL
        return {
            "base_url": base_url,
            "model": os.environ.get("KNOWFRAMES_MODEL", "").strip(),
            "key_source": "environment" if has_env_key else None,
        }

    def save(self, base_url: str, model: str, api_key: str) -> dict:
        base_url = normalize_base_url(base_url.strip() or DEFAULT_BASE_URL)
        model = model.strip()
        api_key = api_key.strip()
        if not model:
            raise ValueError("请输入模型名。")
        if api_key and any(not 33 <= ord(char) <= 126 for char in api_key):
            raise ValueError("请输入不含空格或换行的 API Key。")

        with self._write_lock:
            if api_key:
                protected_key = b64encode(_crypt_key(api_key.encode("ascii"))).decode("ascii")
            else:
                saved = self._read()
                if saved is None:
                    raise ValueError("首次保存本地配置时请输入 API Key。")
                if saved["base_url"] != base_url:
                    raise ValueError("更换 API 地址时，请输入该地址对应的 API Key。")
                protected_key = saved["protected_key"]
            data = {"base_url": base_url, "model": model, "protected_key": protected_key}
            with TemporaryDirectory(prefix=".knowframes-model-", dir=self.path.parent) as directory:
                staged = Path(directory) / self.path.name
                staged.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
                staged.replace(self.path)
        return {"base_url": base_url, "model": model, "key_source": "local"}

    def clear(self) -> dict:
        with self._write_lock:
            self.path.unlink(missing_ok=True)
            return self.public_settings()

    def model(self) -> ChatModel:
        saved = self._read()
        if saved is None:
            if not all(os.environ.get(name, "").strip() for name in ("KNOWFRAMES_API_KEY", "KNOWFRAMES_MODEL")):
                raise ValueError("请在网页右上角的「模型配置」中保存 API Key 和模型名。")
            return ChatModel.from_environment()
        try:
            key = _crypt_key(b64decode(saved["protected_key"], validate=True), decrypt=True).decode("ascii")
        except (OSError, ValueError) as error:
            raise ValueError("无法读取已保存的 API Key。请使用原 Windows 账户，或在「模型配置」中重新输入。") from error
        return ChatModel.from_settings(saved["base_url"], saved["model"], key)
