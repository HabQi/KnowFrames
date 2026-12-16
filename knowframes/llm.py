import json
import os
from concurrent.futures import CancelledError
from dataclasses import dataclass, field
from http.client import IncompleteRead
from threading import Event
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


REQUEST_TIMEOUT = 90
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
DEFAULT_BASE_URL = "https://api.openai.com/v1"


@dataclass
class RequestControl:
    stopped: Event = field(default_factory=Event)
    limited: Event = field(default_factory=Event)


def normalize_base_url(value: str) -> str:
    base_url = value.strip().rstrip("/")
    address_error = "请输入不含凭证、查询参数或片段的 HTTPS 地址，或本机回环 HTTP 地址。"
    try:
        url = urlsplit(base_url)
        port = url.port
    except ValueError:
        raise ValueError(address_error) from None
    local_http = url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        not (url.scheme == "https" or local_http) or not url.hostname
        or url.username is not None or "?" in base_url or "#" in base_url
        or port == 0 or any(char.isspace() or ord(char) < 32 for char in base_url)
    ):
        raise ValueError(address_error)
    return base_url


@dataclass(frozen=True, slots=True)
class ChatModel:
    endpoint: str
    model: str
    api_key: str = field(repr=False)

    @classmethod
    def from_environment(cls) -> "ChatModel":
        api_key = os.environ.get("KNOWFRAMES_API_KEY", "").strip()
        model = os.environ.get("KNOWFRAMES_MODEL", "").strip()
        if not api_key or not model:
            raise ValueError("请设置 KNOWFRAMES_API_KEY 和 KNOWFRAMES_MODEL 后运行在线分析。")
        return cls.from_settings(os.environ.get("KNOWFRAMES_BASE_URL", DEFAULT_BASE_URL), model, api_key)

    @classmethod
    def from_settings(cls, base_url: str, model: str, api_key: str) -> "ChatModel":
        return cls(f"{normalize_base_url(base_url)}/chat/completions", model, api_key)

    def output_options(self, token_limit: int) -> dict:
        options = {"response_format": {"type": "json_object"}}
        if urlsplit(self.endpoint).hostname == "api.deepseek.com":
            return {**options, "max_tokens": token_limit, "thinking": {"type": "disabled"}}
        return {**options, "max_completion_tokens": token_limit}

    def complete(self, payload: bytes, *, control: RequestControl | None = None) -> tuple[dict, dict]:
        request = Request(self.endpoint, payload, {"Content-Type": "application/json"}, method="POST")
        request.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        started = monotonic()
        response = _post_json(request, control or RequestControl())
        elapsed_ms = round((monotonic() - started) * 1000)
        try:
            choice = response["choices"][0]
            finish_reason = choice["finish_reason"]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("模型接口没有返回有效的 Chat Completions 消息。") from error
        if not isinstance(message, dict):
            raise ValueError("模型接口没有返回有效的 Chat Completions 消息。")
        if message.get("refusal") or finish_reason == "content_filter":
            raise ValueError("模型拒绝分析该片段。")
        if finish_reason == "length":
            raise ValueError("模型输出达到长度上限，片段结果不完整。")
        if finish_reason != "stop" or not isinstance(content := message.get("content"), str):
            raise ValueError("模型没有返回完整的文本结果。")
        try:
            data = json.loads(content)
        except ValueError as error:
            raise ValueError("模型结果不是有效的 JSON。") from error
        if not isinstance(data, dict):
            raise ValueError("模型结果必须是 JSON 对象。")
        return data, {
            "response_id": response.get("id"),
            "response_model": response.get("model"),
            "usage": response.get("usage"),
            "elapsed_ms": elapsed_ms,
        }


def _post_json(request: Request, control: RequestControl) -> dict:
    retry = True
    while True:
        if control.stopped.is_set():
            raise CancelledError
        try:
            with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                data = json.load(response)
            if not isinstance(data, dict):
                raise ValueError("接口响应必须是 JSON 对象。")
            return data
        except HTTPError as error:
            error.close()
            if error.code == 429:
                control.limited.set()
            if not retry or error.code not in RETRYABLE_STATUS_CODES:
                raise RuntimeError(f"模型接口返回 HTTP {error.code}。") from None
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as error:
            if not retry:
                raise RuntimeError("连接模型接口失败或请求超时。") from error
        except ValueError as error:
            raise ValueError("模型接口响应不是有效的 JSON 对象。") from error
        retry = False
        control.stopped.wait(1)
