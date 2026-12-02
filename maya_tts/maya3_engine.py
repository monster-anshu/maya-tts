"""GPU backend: a client of the official maya3 engine server (python -m maya3.server).

maya3.server does the heavy lifting: continuous batching with CUDA graphs (224 streams per H100),
admission control (--max-pending, --queue-deadline-ms) and cancellation. This module only speaks
its WebSocket protocol (/v1/tts/stream, docstring of maya3/server.py):

    -> {"type": "speak", "context_id", "text", "language", "voice", "binary": true, "normalize", ...}
    <- binary frames: uint32-LE len(context_id) | context_id | PCM s16le 24 kHz mono
    <- {"type": "end", "context_id", "reason", ...} | {"type": "error", "context_id", "code", "error"}
    -> {"type": "cancel", "context_id"}            closing the socket cancels all its contexts

One upstream socket per client connection, so a client hang-up cancels exactly its own requests.
"""

import asyncio
import contextlib
import json
import logging
import struct
import urllib.error
import urllib.request
import uuid
from collections.abc import AsyncIterator
from urllib.parse import urlsplit, urlunsplit

import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from .config import Settings
from .engine import InvalidRequest, Job, Unavailable

log = logging.getLogger("maya_tts.maya3")


class Maya3Engine:
    known_voices = False  # maya3.server has registered clones too; it validates voices itself
    supports_clone = False  # register clones on maya3.server: POST /v1/voices

    def __init__(self, settings: Settings):
        self.settings = settings
        parts = urlsplit(settings.maya3_url)
        scheme = "https" if parts.scheme == "wss" else "http"
        self._health_url = urlunsplit((scheme, parts.netloc, "/health", "", ""))

    async def start(self) -> None:
        ok, body = await self.health()
        log.info("maya3 at %s: %s", self.settings.maya3_url, "ready" if ok else f"not ready yet ({body})")

    async def stop(self) -> None:
        pass

    async def health(self) -> tuple[bool, dict]:
        def get():
            try:
                with urllib.request.urlopen(self._health_url, timeout=2) as r:
                    return r.status == 200, json.load(r)
            except urllib.error.HTTPError as e:  # 503 while loading
                return False, {"status": e.code}
            except OSError as e:
                return False, {"error": str(e)}

        ok, body = await asyncio.to_thread(get)
        return ok, {"backend": "maya3", "upstream": self.settings.maya3_url, "upstream_health": body}

    @contextlib.asynccontextmanager
    async def session(self):
        try:
            ws = await connect(self.settings.maya3_url, max_size=None, ping_interval=20)
        except OSError as e:
            raise Unavailable(f"maya3 server unreachable: {e}") from e
        session = _Session(ws)
        try:
            yield session
        finally:
            await session.close()


class _Session:
    def __init__(self, ws):
        self._ws = ws
        self._contexts: dict[str, asyncio.Queue] = {}
        self._reader = asyncio.create_task(self._read())

    async def close(self):
        self._reader.cancel()
        await self._ws.close()  # maya3.server cancels this socket's contexts

    async def _read(self):
        """Route upstream messages to their context's queue."""
        try:
            async for msg in self._ws:
                if isinstance(msg, bytes):
                    (n,) = struct.unpack_from("<I", msg)
                    q = self._contexts.get(msg[4:4 + n].decode())
                    if q:
                        q.put_nowait(("audio", msg[4 + n:]))
                    continue
                m = json.loads(msg)
                q = self._contexts.get(m.get("context_id"))
                if q and m.get("type") in ("end", "error"):
                    q.put_nowait((m["type"], m))
                elif m.get("type") == "error":
                    log.warning("maya3 error: %s", m)
        except ConnectionClosed:
            pass
        finally:
            for q in self._contexts.values():
                q.put_nowait(("error", {"code": "unavailable", "error": "maya3 connection closed"}))

    async def synthesize(self, job: Job) -> AsyncIterator[np.ndarray]:
        if self._reader.done():
            raise Unavailable("maya3 connection closed")
        cid = uuid.uuid4().hex
        q: asyncio.Queue = asyncio.Queue()
        self._contexts[cid] = q
        finished = False
        try:
            speak = {"type": "speak", "context_id": cid, "text": job.text, "language": job.lang,
                     "binary": True, "normalize": job.normalize, **job.sampling}
            if job.voice:
                speak["voice"] = job.voice
            await self._ws.send(json.dumps(speak))
            while True:
                kind, data = await q.get()
                if kind == "audio":
                    yield np.frombuffer(data, "<i2").astype(np.float32) / 32768.0
                elif kind == "end":
                    finished = True
                    return
                else:
                    finished = True
                    error = data.get("error") or data.get("code") or "maya3 error"
                    if data.get("code") == "invalid_request":
                        raise InvalidRequest(error)
                    raise Unavailable(f"{data.get('code')}: {error}")
        finally:
            del self._contexts[cid]
            if not finished:  # consumer stopped early (client hung up): free the GPU seat
                with contextlib.suppress(ConnectionClosed):
                    await self._ws.send(json.dumps({"type": "cancel", "context_id": cid}))
