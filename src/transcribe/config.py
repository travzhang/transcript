import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    model: str = "turbo"
    device: str | None = None
    max_upload_mb: int = 500
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        return cls(
            model=env.get("TRANSCRIBE_MODEL", cls.model),
            device=env.get("TRANSCRIBE_DEVICE") or None,
            max_upload_mb=int(env.get("TRANSCRIBE_MAX_UPLOAD_MB", cls.max_upload_mb)),
            host=env.get("TRANSCRIBE_HOST", cls.host),
            port=int(env.get("TRANSCRIBE_PORT", cls.port)),
        )
