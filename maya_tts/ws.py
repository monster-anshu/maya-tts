"""Streaming TTS over WebSocket: WS /v1/tts/live, JSON messages.

pipecat's SmallestTTSService speaks this message format: point it at url="ws://host:port/v1/tts/live".
Request:  {"text", "voice_id", "language", "sample_rate", "output_format": "pcm", "word_timestamps"}
Replies:  {"status": "chunk", "request_id", "data": {"audio": <b64 s16le>}}* then
          {"status": "complete", "request_id"} or {"status": "error", "request_id", "error"}.
          With "word_timestamps": true, {"status": "word_timestamp", "request_id",
          "data": {"word", "start", "end"}} messages (seconds, estimated) come before "complete".
Optional: "speed" 0.5-2.0 (pitch-preserving time-stretch; 1.0 = no processing).
Ignored:  model, session_id.

Pipelining: each request starts generating as soon as it arrives (up to MAYA_MAX_INFLIGHT per
socket), so the next sentence is ready when the current one ends. Replies are still sent strictly
in request order, one request at a time. Closing the socket cancels everything in flight.
"""

import asyncio
import base64
import json
import logging
import time
import uuid

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from .audio import SAMPLE_RATE, Resampler, Stretcher, estimate_word_times, to_pcm16
from .auth import authorized
from .config import settings
from .engine import InvalidRequest, Job, Unavailable, validate

log = logging.getLogger("maya_tts.ws")
router = APIRouter()
_TERMINAL = ("complete", "error")


@router.websocket("/v1/tts/live")
async def tts_live(ws: WebSocket):
    if not authorized(ws.headers):
        await ws.close(code=1008, reason="invalid or missing API key")
        return
    await ws.accept()
    engine = ws.app.state.engine
    try:
        async with engine.session() as session:
            await _serve(ws, engine, session)
    except Unavailable as e:  # backend unreachable when the socket opened
        await ws.send_json({"status": "error", "request_id": None, "error": str(e)})
        await ws.close(code=1013, reason="try again later")


async def _serve(ws: WebSocket, engine, session):
    order: asyncio.Queue = asyncio.Queue()  # one reply queue per request, in arrival order
    inflight = asyncio.Semaphore(max(1, settings.max_inflight))
    producers: set[asyncio.Task] = set()

    async def send_in_order():
        while True:
            replies = await order.get()
            while True:
                msg = await replies.get()
                await ws.send_json(msg)
                if msg["status"] in _TERMINAL:
                    break

    sender = asyncio.create_task(send_in_order())
    try:
        while True:
            text = await ws.receive_text()
            try:
                msg = json.loads(text)
                if not isinstance(msg, dict):
                    raise ValueError
            except ValueError:
                msg = {"_error": "message must be a JSON object"}
            replies: asyncio.Queue = asyncio.Queue()
            await order.put(replies)
            task = asyncio.create_task(_produce(engine, session, msg, replies, inflight))
            producers.add(task)
            task.add_done_callback(producers.discard)
    except (WebSocketDisconnect, RuntimeError):  # client gone (RuntimeError: socket already closed)
        pass
    finally:
        for t in (sender, *producers):
            t.cancel()
        await asyncio.gather(sender, *producers, return_exceptions=True)


def _parse(msg: dict, known_voices: bool) -> tuple[Job, int, float]:
    if "_error" in msg:
        raise InvalidRequest(msg["_error"])
    if msg.get("output_format", "pcm") != "pcm":
        raise InvalidRequest("only output_format=pcm is supported")
    try:
        rate = int(msg.get("sample_rate") or SAMPLE_RATE)
    except (TypeError, ValueError):
        raise InvalidRequest("sample_rate must be an integer") from None
    if not 8000 <= rate <= 48000:
        raise InvalidRequest("sample_rate must be 8000-48000")
    try:
        speed = float(msg.get("speed") or 1.0)
    except (TypeError, ValueError):
        raise InvalidRequest("speed must be a number") from None
    if not 0.5 <= speed <= 2.0:
        raise InvalidRequest("speed must be 0.5-2.0")
    text = str(msg.get("text") or "")
    lang = str(msg.get("language") or "en").split("-")[0].lower()  # "en-US" -> "en"
    voice = str(msg.get("voice_id") or "Ahana")
    if text.strip():
        voice = validate(text, lang, voice, settings.max_chars, known_voices)
    return Job(text=text, lang=lang, voice=voice), rate, speed


async def _produce(engine, session, msg: dict, replies: asyncio.Queue, inflight: asyncio.Semaphore):
    """Generate one request into its reply queue; always ends with a terminal message."""
    rid = str(uuid.uuid4())

    def emit(status, **fields):
        replies.put_nowait({"status": status, "request_id": rid, **fields})

    try:
        job, rate, speed = _parse(msg, engine.known_voices)
    except InvalidRequest as e:
        emit("error", error=str(e))
        return
    if not job.text.strip():  # blank text is a keepalive
        emit("complete")
        return

    stretch = Stretcher(speed)
    resample = Resampler(rate)
    prebuffer = bytearray()
    prebuffer_bytes = settings.prebuffer_ms * rate // 1000 * 2
    started = prebuffer_bytes == 0
    samples, ttfb, t0 = 0, None, time.perf_counter()

    def emit_audio(pcm: bytes):
        if pcm:
            emit("chunk", data={"audio": base64.b64encode(pcm).decode()})

    try:
        async with inflight:
            chunks = session.synthesize(job)
            try:
                async for chunk in chunks:
                    ttfb = ttfb or time.perf_counter() - t0
                    samples += chunk.size
                    pcm = to_pcm16(resample(stretch(chunk)))
                    if not started:
                        prebuffer += pcm
                        if len(prebuffer) < prebuffer_bytes:
                            continue
                        pcm, started = bytes(prebuffer), True
                    emit_audio(pcm)
            finally:
                await chunks.aclose()  # on cancel: stops the job and frees its seat
        tail = to_pcm16(resample(stretch(np.zeros(0, np.float32), last=True), last=True))  # flush both
        emit_audio(tail if started else bytes(prebuffer) + tail)  # short audio never filled the prebuffer
    except (InvalidRequest, Unavailable) as e:
        emit("error", error=str(e))
        return
    except Exception as e:
        log.exception("request %s failed", rid)
        emit("error", error=str(e))
        return

    duration = samples / SAMPLE_RATE / speed
    if msg.get("word_timestamps"):
        for word, start, end in estimate_word_times(job.text, duration):
            emit("word_timestamp", data={"word": word, "start": start, "end": end})
    emit("complete")
    wall = time.perf_counter() - t0
    # ttfb includes waiting behind earlier requests (pipelining); rtf counts generation only.
    log.info("ws %s voice=%s lang=%s chars=%d ttfb=%.3fs audio=%.2fs rtf=%.2f",
             rid, job.voice, job.lang, len(job.text), ttfb or 0, duration, (wall - (ttfb or 0)) / max(duration, 1e-6))
