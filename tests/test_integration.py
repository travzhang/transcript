from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from transcribe.app import create_app
from transcribe.config import Settings

SPEECH = Path(__file__).parent / "fixtures" / "speech.m4a"


@pytest.mark.integration
def test_transcribes_real_speech() -> None:
    with TestClient(create_app(Settings(model="tiny", device="cpu"))) as client:
        with SPEECH.open("rb") as file:
            response = client.post("/transcriptions", files={"file": file})

    assert response.status_code == 200
    body = response.json()
    assert body["language"] == "en"
    assert "quick brown fox" in body["text"].lower()
    assert body["segments"]
