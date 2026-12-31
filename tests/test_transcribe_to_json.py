import importlib.util
import json
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn

from transcribe.app import create_app
from transcribe.config import Settings
from transcribe.transcriber import InvalidMediaError, Segment, Transcription

SCRIPT = Path(__file__).parent.parent / "scripts" / "transcribe_to_json.py"
spec = importlib.util.spec_from_file_location("transcribe_to_json", SCRIPT)
assert spec and spec.loader
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


class FakeTranscriber:
    """模拟转写器：内容为 bad 的文件视为无法解码。"""

    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str | None]] = []

    def transcribe(self, path: Path, language: str | None = None) -> Transcription:
        content = path.read_bytes()
        self.calls.append((content, language))
        if content == b"bad":
            raise InvalidMediaError("文件中没有可解码的音频")
        return Transcription(
            text="你好",
            language=language or "zh",
            duration=1.5,
            segments=[Segment(start=0.0, end=1.5, text="你好")],
        )


@pytest.fixture
def transcriber() -> FakeTranscriber:
    return FakeTranscriber()


@pytest.fixture
def sock() -> Iterator[socket.socket]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        yield sock


@pytest.fixture
def url(sock: socket.socket, transcriber: FakeTranscriber) -> Iterator[str]:
    """在后台线程启动真实的 HTTP 服务，返回其地址。"""
    app = create_app(Settings(), transcriber)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
    thread.start()
    while not server.started:
        assert thread.is_alive()
        time.sleep(0.01)
    yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    server.should_exit = True
    thread.join()


def test_writes_json(url: str, transcriber: FakeTranscriber, tmp_path: Path) -> None:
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


def test_processes_directory_and_continues_after_failure(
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


def test_rejects_conflicting_outputs(tmp_path: Path) -> None:
    """多个输入会写入同一个 JSON 文件时，提前报错。"""
    for name in ("a.mp3", "a.wav"):
        (tmp_path / name).write_bytes(b"media")

    assert script.main([str(tmp_path), "-o", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()


def test_rejects_missing_input(tmp_path: Path) -> None:
    """输入路径不存在时报错。"""
    assert script.main([str(tmp_path / "missing.mp3")]) == 1


def test_reports_unavailable_service(
    sock: socket.socket, tmp_path: Path, capsys: pytest.CaptureFixture[str]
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
