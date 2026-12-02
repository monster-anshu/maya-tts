"""Run the Maya2 TTS server. Settings come from env vars: see maya_tts/config.py."""

import logging

import uvicorn

from maya_tts.config import settings

if __name__ == "__main__":
    # mlx keeps the model in this process, so it must be one process. The maya3 adapter is stateless.
    workers = settings.workers if settings.backend == "maya3" else 1
    logging.getLogger("uvicorn").info("backend=%s workers=%d", settings.backend, workers)
    uvicorn.run("maya_tts.app:app", host=settings.host, port=settings.port, workers=workers, ws_ping_interval=20)
