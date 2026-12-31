"""HTTP 接口：健康检查和音视频转写。"""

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
    """创建 FastAPI 应用。transcriber 参数供测试时注入模拟实现。"""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # 启动时加载一次模型，之后所有请求共用
        app.state.transcriber = transcriber or WhisperTranscriber(
            settings.model, settings.device
        )
        yield

    app = FastAPI(title="transcribe", lifespan=lifespan)

    @app.get("/health", summary="健康检查")
    def health() -> dict[str, str]:
        """检查服务是否正常运行。"""
        return {"status": "ok"}

    # 普通的 `def` 会在线程池中运行，推理时不会阻塞事件循环。
    @app.post("/transcriptions", summary="转写音视频")
    def create_transcription(
        request: Request,
        file: Annotated[UploadFile, File(description="音频或视频文件")],
        language: Annotated[
            str | None,
            Form(description="语言代码，如 zh、en；不填则自动识别"),
        ] = None,
    ) -> Transcription:
        """上传音频或视频文件，返回识别出的文字和分段时间戳。"""
        if language and not is_supported_language(language):
            raise HTTPException(422, f"不支持的语言：{language}")
        if not file.size:
            raise HTTPException(400, "文件为空")
        if file.size > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"文件超过 {settings.max_upload_mb} MB 的大小限制")

        # 先把上传内容存为临时文件供 ffmpeg 读取，处理完后自动删除
        with tempfile.TemporaryDirectory(prefix="transcribe-") as tmp:
            path = Path(tmp) / "upload"
            with path.open("wb") as out:
                shutil.copyfileobj(file.file, out)
            try:
                return request.app.state.transcriber.transcribe(path, language or None)
            except InvalidMediaError as exc:
                raise HTTPException(400, str(exc)) from exc

    return app
