import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from . import http, ws
from .config import settings
from .engine import create_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # mlx: loads and warms the model before accepting traffic. maya3: just checks the upstream.
    app.state.engine = create_engine(settings)
    await app.state.engine.start()
    yield
    await app.state.engine.stop()


app = FastAPI(title="Maya2 TTS", lifespan=lifespan)
app.include_router(http.router)
app.include_router(http.api)
app.include_router(ws.router)
