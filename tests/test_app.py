import asyncio
import gc
import json
import threading
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx2
import pytest
from conftest import bind_free_port, serve
from fastapi.testclient import TestClient

from transcribe.app import create_app
from transcribe.config import Settings
from transcribe.transcriber import (
    InvalidMediaError,
    Segment,
    StreamEnd,
    StreamEvent,
    StreamStart,
    Transcription,
)


class FakeTranscriber:
    """模拟转写器：记录调用参数，并返回固定结果或抛出指定异常。"""

    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str | None]] = []
        self.paths: list[Path] = []
        self.max_lengths: list[int] = []
        self.error: Exception | None = None
        self.stream_error: Exception | None = None

    def transcribe(
        self, path: Path, language: str | None = None, max_length: int = 0
    ) -> Transcription:
        self.calls.append((path.read_bytes(), language))
        self.paths.append(path)
        self.max_lengths.append(max_length)
        if self.error:
            raise self.error
        return Transcription(
            text="你好",
            language=language or "zh",
            duration=1.5,
            segments=[Segment(start=0.0, end=1.5, text="你好")],
        )

    def stream(
        self, path: Path, language: str | None = None, max_length: int = 0
    ) -> AsyncIterator[StreamEvent]:
        result = self.transcribe(path, language, max_length)

        async def events() -> AsyncIterator[StreamEvent]:
            yield StreamStart(result.language, result.duration)
            for segment in result.segments:
                yield segment
            if self.stream_error:
                raise self.stream_error
            yield StreamEnd(result.text)

        return events()


@pytest.fixture
def transcriber() -> FakeTranscriber:
    return FakeTranscriber()


@pytest.fixture
def client(transcriber: FakeTranscriber) -> Iterator[TestClient]:
    app = create_app(Settings(max_upload_mb=1), transcriber)
    with TestClient(app) as client:
        yield client


# 两个转写接口的校验规则相同
both_endpoints = pytest.mark.parametrize(
    "url", ["/transcriptions", "/transcriptions/stream"]
)


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    """把 SSE 响应解析为 (事件名, 数据) 列表。"""
    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def test_health(client: TestClient) -> None:
    """健康检查接口返回正常状态。"""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_returns_transcription(
    client: TestClient, transcriber: FakeTranscriber
) -> None:
    """返回转写结果；未指定语言时交给模型自动识别。"""
    response = client.post("/transcriptions", files={"file": ("a.mp3", b"media")})

    assert response.status_code == 200
    assert response.json() == {
        "text": "你好",
        "language": "zh",
        "duration": 1.5,
        "segments": [{"start": 0.0, "end": 1.5, "text": "你好"}],
    }
    assert transcriber.calls == [(b"media", None)]


def test_passes_language(client: TestClient, transcriber: FakeTranscriber) -> None:
    """指定的语言会传给转写器。"""
    response = client.post(
        "/transcriptions",
        files={"file": ("a.mp4", b"media")},
        data={"language": "en"},
    )

    assert response.status_code == 200
    assert transcriber.calls == [(b"media", "en")]


def test_streams_transcription(
    client: TestClient, transcriber: FakeTranscriber
) -> None:
    """流式接口通过 SSE 依次返回开始、分段和结束事件，中文保持原样。"""
    response = client.post(
        "/transcriptions/stream",
        files={"file": ("a.mp3", b"media")},
        data={"language": "zh"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "你好" in response.text
    assert parse_sse(response.text) == [
        ("start", {"language": "zh", "duration": 1.5}),
        ("segment", {"start": 0.0, "end": 1.5, "text": "你好"}),
        ("end", {"text": "你好"}),
    ]
    assert transcriber.calls == [(b"media", "zh")]


def test_stream_reports_failure(
    client: TestClient, transcriber: FakeTranscriber
) -> None:
    """流式转写中途失败时，以 error 事件结束。"""
    transcriber.stream_error = RuntimeError("内部错误")

    response = client.post("/transcriptions/stream", files={"file": ("a.mp3", b"x")})

    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["start", "segment", "error"]
    assert events[-1][1] == {"detail": "转写失败"}


def test_disconnecting_closes_stream(
    transcriber: FakeTranscriber, monkeypatch: pytest.MonkeyPatch
) -> None:
    """客户端断开后立即关闭流，即使此时还有数据没发完，也不会等到垃圾回收。"""
    closed = threading.Event()
    stalled = threading.Event()
    app = create_app(Settings(), transcriber)

    async def endless_events() -> AsyncIterator[StreamEvent]:
        loop = asyncio.get_running_loop()
        try:
            while True:
                # 客户端不读取数据，缓冲区填满后会停在 yield 处，定时器随之触发
                timer = loop.call_later(0.2, stalled.set)
                yield Segment(start=0.0, end=1.5, text="你好" * 10000)
                timer.cancel()
        finally:
            closed.set()

    monkeypatch.setattr(transcriber, "stream", lambda *args: endless_events())
    gc.disable()
    try:
        with bind_free_port() as sock, serve(app, sock) as url:
            stream_url = f"{url}/transcriptions/stream"
            with httpx2.stream("POST", stream_url, files={"file": b"media"}):
                assert stalled.wait(timeout=5)
            assert closed.wait(timeout=5)
    finally:
        gc.enable()


@pytest.mark.parametrize(
    ("url", "data", "expected"),
    [
        ("/transcriptions", {}, 0),
        ("/transcriptions", {"max_length": "20"}, 20),
        ("/transcriptions/stream", {}, 16),
        ("/transcriptions/stream", {"max_length": "0"}, 0),
    ],
)
def test_passes_max_length(
    client: TestClient,
    transcriber: FakeTranscriber,
    url: str,
    data: dict[str, str],
    expected: int,
) -> None:
    """每段的最大字符数会传给转写器；只有流式接口默认限制为 16。"""
    response = client.post(url, files={"file": ("a.mp3", b"media")}, data=data)

    assert response.status_code == 200
    assert transcriber.max_lengths == [expected]


@both_endpoints
def test_rejects_negative_max_length(client: TestClient, url: str) -> None:
    """最大字符数不能为负数。"""
    response = client.post(
        url, files={"file": ("a.mp3", b"media")}, data={"max_length": "-1"}
    )

    assert response.status_code == 422


@both_endpoints
def test_rejects_unknown_language(
    client: TestClient, transcriber: FakeTranscriber, url: str
) -> None:
    """拒绝不支持的语言代码。"""
    response = client.post(
        url,
        files={"file": ("a.mp3", b"media")},
        data={"language": "klingon"},
    )

    assert response.status_code == 422
    assert transcriber.calls == []


@both_endpoints
def test_requires_file(client: TestClient, url: str) -> None:
    """必须上传文件。"""
    assert client.post(url).status_code == 422


@both_endpoints
def test_rejects_empty_file(
    client: TestClient, transcriber: FakeTranscriber, url: str
) -> None:
    """拒绝空文件。"""
    response = client.post(url, files={"file": ("a.mp3", b"")})

    assert response.status_code == 400
    assert transcriber.calls == []


@both_endpoints
@pytest.mark.parametrize(("extra_bytes", "status"), [(0, 200), (1, 413)])
def test_enforces_upload_limit(
    client: TestClient, url: str, extra_bytes: int, status: int
) -> None:
    """文件大小刚好等于上限时允许，超出 1 字节即拒绝。"""
    body = b"x" * (1024 * 1024 + extra_bytes)

    response = client.post(url, files={"file": ("a.mp3", body)})

    assert response.status_code == status


@both_endpoints
def test_reports_undecodable_media(
    client: TestClient, transcriber: FakeTranscriber, url: str
) -> None:
    """文件无法解码时返回 400 和错误信息。"""
    transcriber.error = InvalidMediaError("文件中没有可解码的音频")

    response = client.post(url, files={"file": ("a.txt", b"text")})

    assert response.status_code == 400
    assert response.json() == {"detail": "文件中没有可解码的音频"}


@both_endpoints
@pytest.mark.parametrize("error", [None, InvalidMediaError("bad")])
def test_removes_temporary_file(
    client: TestClient, transcriber: FakeTranscriber, url: str, error: Exception | None
) -> None:
    """无论转写成功还是失败，临时文件都会被删除。"""
    transcriber.error = error

    client.post(url, files={"file": ("a.mp3", b"media")})

    assert len(transcriber.paths) == 1
    assert not transcriber.paths[0].exists()
