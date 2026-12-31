import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from transcribe.app import create_app
from transcribe.config import Settings

SPEECH = Path(__file__).parent / "fixtures" / "speech.m4a"


@pytest.mark.integration
def test_transcribes_real_speech() -> None:
    """使用真实的 Whisper tiny 模型转写一段英文语音。"""
    with TestClient(create_app(Settings(model="tiny", device="cpu"))) as client:
        with SPEECH.open("rb") as file:
            response = client.post("/transcriptions", files={"file": file})

    assert response.status_code == 200
    body = response.json()
    assert body["language"] == "en"
    assert "quick brown fox" in body["text"].lower()
    assert body["segments"]


@pytest.mark.integration
def test_streams_real_speech() -> None:
    """使用真实的 Whisper tiny 模型流式转写，并限制每段长度。"""
    with TestClient(create_app(Settings(model="tiny", device="cpu"))) as client:
        with SPEECH.open("rb") as file:
            response = client.post("/transcriptions/stream", files={"file": file})

    assert response.status_code == 200
    data = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    start, *segments, end = data
    assert start["language"] == "en"
    assert len(segments) > 1
    assert all(len(segment["text"]) <= 16 for segment in segments)
    assert " ".join(segment["text"] for segment in segments) == end["text"]
    assert "quick brown fox" in end["text"].lower()
