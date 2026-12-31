import json
import socket
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from types import ModuleType

import pytest
import transcribe_stream_to_json
import transcribe_to_json
from conftest import bind_free_port, serve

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
    """模拟转写器：内容为 bad 的文件视为无法解码。"""

    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str | None]] = []
        self.max_lengths: list[int] = []
        # 流式转写输出分段后的行为：抛出异常，或不发送结束事件
        self.stream_error: Exception | None = None
        self.skip_end = False

    def transcribe(
        self, path: Path, language: str | None = None, max_length: int = 0
    ) -> Transcription:
        content = path.read_bytes()
        self.calls.append((content, language))
        self.max_lengths.append(max_length)
        if content == b"bad":
            raise InvalidMediaError("文件中没有可解码的音频")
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
            if not self.skip_end:
                yield StreamEnd(result.text)

        return events()


@pytest.fixture(params=[transcribe_to_json, transcribe_stream_to_json])
def script(request: pytest.FixtureRequest) -> ModuleType:
    """依次返回普通脚本和流式脚本，两者的基本行为应当一致。"""
    return request.param


@pytest.fixture
def transcriber() -> FakeTranscriber:
    return FakeTranscriber()


@pytest.fixture
def sock() -> Iterator[socket.socket]:
    with bind_free_port() as sock:
        yield sock


@pytest.fixture
def url(sock: socket.socket, transcriber: FakeTranscriber) -> Iterator[str]:
    """在后台线程启动真实的 HTTP 服务，返回其地址。"""
    with serve(create_app(Settings(), transcriber), sock) as url:
        yield url


def test_writes_json(
    script: ModuleType, url: str, transcriber: FakeTranscriber, tmp_path: Path
) -> None:
    """把接口返回的数据写入输出文件夹，中文保持原样。"""
    content = bytes(range(256)) * 5000  # 超过一个分块，覆盖分块上传
    media = tmp_path / "会议.mp3"
    media.write_bytes(content)
    output = tmp_path / "out" / "nested"

    code = script.main([str(media), "-o", str(output), "-l", "en", "--url", url])

    assert code == 0
    assert transcriber.calls == [(content, "en")]
    assert [item.name for item in output.iterdir()] == ["会议.json"]
    text = (output / "会议.json").read_text(encoding="utf-8")
    assert "你好" in text
    assert json.loads(text) == {
        "text": "你好",
        "language": "en",
        "duration": 1.5,
        "segments": [{"start": 0.0, "end": 1.5, "text": "你好"}],
    }


@pytest.mark.parametrize(
    ("script", "options", "expected"),
    [
        (transcribe_to_json, [], 0),
        (transcribe_to_json, ["-m", "20"], 20),
        (transcribe_stream_to_json, [], 16),
        (transcribe_stream_to_json, ["-m", "0"], 0),
    ],
)
def test_passes_max_length(
    script: ModuleType,
    options: list[str],
    expected: int,
    url: str,
    transcriber: FakeTranscriber,
    tmp_path: Path,
) -> None:
    """未指定每段长度时使用接口的默认值。"""
    media = tmp_path / "a.mp3"
    media.write_bytes(b"media")

    code = script.main(
        [str(media), "-o", str(tmp_path / "out"), "--url", url, *options]
    )

    assert code == 0
    assert transcriber.max_lengths == [expected]


def test_stream_prints_segments(
    url: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """流式脚本会打印每个分段。"""
    media = tmp_path / "a.mp3"
    media.write_bytes(b"media")

    transcribe_stream_to_json.main(
        [str(media), "-o", str(tmp_path / "out"), "--url", url]
    )

    assert "[0.00 - 1.50] 你好" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("stream_error", "message"),
    [(RuntimeError("内部错误"), "转写失败"), (None, "连接提前结束")],
)
def test_stream_does_not_save_incomplete_result(
    url: str,
    transcriber: FakeTranscriber,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stream_error: Exception | None,
    message: str,
) -> None:
    """流式转写中途失败或连接提前结束时报错，不保存不完整的结果。"""
    transcriber.stream_error = stream_error
    transcriber.skip_end = True
    media = tmp_path / "a.mp3"
    media.write_bytes(b"media")
    output = tmp_path / "out"

    code = transcribe_stream_to_json.main([str(media), "-o", str(output), "--url", url])

    assert code == 1
    assert list(output.iterdir()) == []
    assert message in capsys.readouterr().err


def test_ignores_keep_alive_comments() -> None:
    """解析 SSE 时忽略保持连接用的注释。"""
    lines = [b": ping\n", b"\n", b"event: end\n", b'data: {"text": "a: b"}\n', b"\n"]

    events = list(transcribe_stream_to_json.parse_events(lines))

    assert events == [("end", {"text": "a: b"})]


def test_processes_directory_and_continues_after_failure(
    script: ModuleType,
    url: str,
    transcriber: FakeTranscriber,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """批量处理文件夹；单个文件失败不影响其他文件，也不写入结果。"""
    (tmp_path / "a.mp3").write_bytes(b"bad")
    (tmp_path / "b.MP4").write_bytes(b"good")
    (tmp_path / "notes.txt").write_text("ignore me")
    output = tmp_path / "out"

    code = script.main([str(tmp_path), "-o", str(output), "--url", url])

    assert code == 1
    assert transcriber.calls == [(b"bad", None), (b"good", None)]
    assert [item.name for item in output.iterdir()] == ["b.json"]
    assert "文件中没有可解码的音频" in capsys.readouterr().err


def test_rejects_conflicting_outputs(script: ModuleType, tmp_path: Path) -> None:
    """多个输入会写入同一个 JSON 文件时，提前报错。"""
    for name in ("a.mp3", "a.wav"):
        (tmp_path / name).write_bytes(b"media")

    assert script.main([str(tmp_path), "-o", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()


def test_rejects_missing_input(script: ModuleType, tmp_path: Path) -> None:
    """输入路径不存在时报错。"""
    assert script.main([str(tmp_path / "missing.mp3")]) == 1


def test_reports_unavailable_service(
    script: ModuleType,
    sock: socket.socket,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """服务未启动时给出提示。"""
    media = tmp_path / "a.mp3"
    media.write_bytes(b"media")
    url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    sock.close()

    code = script.main(
        [str(media), "-o", str(tmp_path / "out"), "--url", url, "--timeout", "5"]
    )

    assert code == 1
    assert "无法连接服务" in capsys.readouterr().err
