from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from transcribe.app import create_app
from transcribe.config import Settings
from transcribe.transcriber import InvalidMediaError, Segment, Transcription


class FakeTranscriber:
    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str | None]] = []
        self.paths: list[Path] = []
        self.error: Exception | None = None

    def transcribe(self, path: Path, language: str | None = None) -> Transcription:
        self.calls.append((path.read_bytes(), language))
        self.paths.append(path)
        if self.error:
            raise self.error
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
def client(transcriber: FakeTranscriber) -> Iterator[TestClient]:
    app = create_app(Settings(max_upload_mb=1), transcriber)
    with TestClient(app) as client:
        yield client


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_returns_transcription(
    client: TestClient, transcriber: FakeTranscriber
) -> None:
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
    response = client.post(
        "/transcriptions",
        files={"file": ("a.mp4", b"media")},
        data={"language": "en"},
    )

    assert response.status_code == 200
    assert transcriber.calls == [(b"media", "en")]


def test_rejects_unknown_language(
    client: TestClient, transcriber: FakeTranscriber
) -> None:
    response = client.post(
        "/transcriptions",
        files={"file": ("a.mp3", b"media")},
        data={"language": "klingon"},
    )

    assert response.status_code == 422
    assert transcriber.calls == []


def test_requires_file(client: TestClient) -> None:
    assert client.post("/transcriptions").status_code == 422


def test_rejects_empty_file(client: TestClient, transcriber: FakeTranscriber) -> None:
    response = client.post("/transcriptions", files={"file": ("a.mp3", b"")})

    assert response.status_code == 400
    assert transcriber.calls == []


@pytest.mark.parametrize(("extra_bytes", "status"), [(0, 200), (1, 413)])
def test_enforces_upload_limit(
    client: TestClient, extra_bytes: int, status: int
) -> None:
    body = b"x" * (1024 * 1024 + extra_bytes)

    response = client.post("/transcriptions", files={"file": ("a.mp3", body)})

    assert response.status_code == status


def test_reports_undecodable_media(
    client: TestClient, transcriber: FakeTranscriber
) -> None:
    transcriber.error = InvalidMediaError("file contains no decodable audio")

    response = client.post("/transcriptions", files={"file": ("a.txt", b"text")})

    assert response.status_code == 400
    assert response.json() == {"detail": "file contains no decodable audio"}


@pytest.mark.parametrize("error", [None, InvalidMediaError("bad")])
def test_removes_temporary_file(
    client: TestClient, transcriber: FakeTranscriber, error: Exception | None
) -> None:
    transcriber.error = error

    client.post("/transcriptions", files={"file": ("a.mp3", b"media")})

    assert len(transcriber.paths) == 1
    assert not transcriber.paths[0].exists()
