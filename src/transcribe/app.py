import shutil
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile

from transcribe.config import Settings
from transcribe.transcriber import (
    InvalidMediaError,
    Transcriber,
    Transcription,
    WhisperTranscriber,
    is_supported_language,
)


def create_app(
    settings: Settings | None = None, transcriber: Transcriber | None = None
) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.transcriber = transcriber or WhisperTranscriber(
            settings.model, settings.device
        )
        yield

    app = FastAPI(title="transcribe", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # A plain `def` runs in the thread pool, so inference does not block the event loop.
    @app.post("/transcriptions")
    def create_transcription(
        request: Request,
        file: Annotated[UploadFile, File(description="Audio or video file")],
        language: Annotated[
            str | None,
            Form(description="Language code such as zh or en; detected if omitted"),
        ] = None,
    ) -> Transcription:
        if language and not is_supported_language(language):
            raise HTTPException(422, f"unsupported language: {language}")
        if not file.size:
            raise HTTPException(400, "file is empty")
        if file.size > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"file exceeds {settings.max_upload_mb} MB")

        with tempfile.TemporaryDirectory(prefix="transcribe-") as tmp:
            path = Path(tmp) / "upload"
            with path.open("wb") as out:
                shutil.copyfileobj(file.file, out)
            try:
                return request.app.state.transcriber.transcribe(path, language or None)
            except InvalidMediaError as exc:
                raise HTTPException(400, str(exc)) from exc

    return app
