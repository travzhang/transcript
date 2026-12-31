"""服务配置，可通过环境变量覆盖默认值。"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """服务运行配置。"""

    # Whisper 模型名称，或本地 ggml 模型文件的路径
    model: str = "turbo"
    # 设为 cpu 时只用 CPU 推理；为 None 时优先使用 GPU
    device: str | None = None
    # 上传文件的大小上限，单位为 MB
    max_upload_mb: int = 500
    # 监听地址和端口，默认只允许本机访问
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_env(cls) -> "Settings":
        """从 TRANSCRIBE_ 开头的环境变量读取配置。"""
        env = os.environ
        return cls(
            model=env.get("TRANSCRIBE_MODEL", cls.model),
            device=env.get("TRANSCRIBE_DEVICE") or None,
            max_upload_mb=int(env.get("TRANSCRIBE_MAX_UPLOAD_MB", cls.max_upload_mb)),
            host=env.get("TRANSCRIBE_HOST", cls.host),
            port=int(env.get("TRANSCRIBE_PORT", cls.port)),
        )
