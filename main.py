"""Maya2 TTS inference API + playground.

Backends (MAYA_BACKEND env var):
  mlx   (default) aruntemme/maya2-native-mlx-8bit via mlx-audio, Apple Silicon.
  torch maya-research/maya2-native via the `maya3` package, Linux + CUDA only.
"""

import base64
import io
import os
import tempfile
import threading
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from scipy.signal import resample_poly
from starlette.concurrency import iterate_in_threadpool

BACKEND = os.environ.get("MAYA_BACKEND", "mlx")
MODEL_ID = os.environ.get(
    "MAYA_MODEL",
    "aruntemme/maya2-native-mlx-8bit" if BACKEND == "mlx" else "maya-research/maya2-native",
)
SAMPLE_RATE = 24000
VOICES = [
    "Ahana", "Vaidehi", "Malini", "Charvi", "Jahnavi", "Anirban", "Nakul", "Vasant",
    "Siddhant", "Satvik", "Abhay", "Nivedita", "Ishwari", "Ritvik", "Vrinda",
    "Sreekar", "Kayal", "Shaunak", "Akshat", "Tanushree",
]
LANGUAGES = {
    "as": "Assamese", "bn": "Bengali", "en": "English", "gu": "Gujarati",
    "hi": "Hindi", "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi",
    "or": "Odia", "pa": "Punjabi", "ta": "Tamil", "te": "Telugu",
}
EMOTION_TAGS = ["[laughs]", "[sighs]", "[whispers]", "[sad]", "[excited]"]

# One generation at a time: neither backend is safe for concurrent calls on one model.
_lock = threading.Lock()
_model = None


def get_model():
    global _model
    if _model is None:
        if BACKEND == "mlx":
            from mlx_audio.tts.utils import load

            _model = load(MODEL_ID)
        elif BACKEND == "torch":
            from maya3 import Maya3TTS

            _model = Maya3TTS.from_pretrained(MODEL_ID, max_seats=1)
        else:
            raise RuntimeError(f"unknown MAYA_BACKEND={BACKEND!r}")
    return _model


def synth_chunks(text, lang, voice=None, ref_audio=None, ref_text=None, ref_lang=None,
                 normalize=True, stream=False, sampling=None):
    """Yield float32 numpy chunks at 24 kHz. Caller must hold _lock."""
    model = get_model()
    if BACKEND == "mlx":
        kwargs = dict(lang_code=lang, normalize=normalize, stream=stream, **(sampling or {}))
        if ref_audio:
            kwargs.update(ref_audio=ref_audio, ref_text=ref_text, ref_lang=ref_lang or lang)
        else:
            kwargs["voice"] = voice
        for r in model.generate(text, **kwargs):
            yield np.asarray(r.audio, dtype=np.float32)
        return
    # torch backend: sampling params are not exposed by maya3's public API.
    if ref_audio:
        voice = "_clone"
        model.register_voice(voice, ref_audio=ref_audio, ref_text=ref_text, lang=ref_lang or lang)
    if stream:
        for pcm in model.stream(text, lang=lang, voice=voice, normalize=normalize):
            yield pcm.astype(np.float32) / 32768.0
    else:
        yield np.asarray(model.generate(text, lang=lang, voice=voice, normalize=normalize), dtype=np.float32)


def to_wav(audio: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


def estimate_word_times(text: str, duration: float) -> list[tuple[str, float, float]]:
    """Split `duration` seconds across words by character count (+1 for the gap after each word).

    shortcut: Maya2 gives no alignment, so times can drift a few hundred ms; use a CTC forced
    aligner (e.g. torchaudio MMS_FA) on the output if precise timing matters.
    """
    words = text.split()
    total = sum(len(w) + 1 for w in words)
    out, t = [], 0.0
    for w in words:
        span = duration * (len(w) + 1) / total
        out.append((w, round(t, 3), round(t + span * len(w) / (len(w) + 1), 3)))
        t += span
    return out


def check(text, lang, voice):
    if not text.strip():
        raise HTTPException(400, "input is empty")
    if lang not in LANGUAGES:
        raise HTTPException(400, f"language {lang!r} must be one of {list(LANGUAGES)}")
    if voice is not None and voice.lower() not in {v.lower() for v in VOICES}:
        raise HTTPException(400, f"voice {voice!r} must be one of {VOICES}")


def render(text, lang, fmt, stream, **kw):
    """Return a full WAV, or stream raw s16le PCM chunks when stream=True."""
    if stream:
        def gen():
            with _lock:
                for chunk in synth_chunks(text, lang, stream=True, **kw):
                    yield to_pcm16(chunk)
        return StreamingResponse(gen(), media_type="audio/pcm",
                                 headers={"X-Sample-Rate": str(SAMPLE_RATE)})
    try:
        with _lock:
            audio = np.concatenate(list(synth_chunks(text, lang, **kw)))
    except ValueError as e:  # bad params / missing ref_text from the model
        raise HTTPException(400, str(e))
    if fmt == "pcm":
        return Response(to_pcm16(audio), media_type="audio/pcm")
    return Response(to_wav(audio), media_type="audio/wav")


app = FastAPI(title="Maya2 TTS")


class SpeechRequest(BaseModel):
    input: str = Field(max_length=5000)
    voice: str = "Ahana"
    language: str = "en"
    response_format: str = Field("wav", pattern="^(wav|pcm)$")
    stream: bool = False  # true: chunked raw s16le PCM, 24 kHz mono
    normalize: bool = True
    # mlx backend only
    temperature: float = Field(0.9, ge=0, le=2)
    top_p: float = Field(1.0, gt=0, le=1)
    top_k: int = Field(64, ge=0)


@app.get("/")
def playground():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"backend": BACKEND, "model": MODEL_ID, "loaded": _model is not None}


@app.get("/v1/voices")
def voices():
    return {"voices": VOICES, "languages": LANGUAGES, "emotion_tags": EMOTION_TAGS,
            "sample_rate": SAMPLE_RATE}


@app.post("/v1/audio/speech")
def speech(req: SpeechRequest):
    check(req.input, req.language, req.voice)
    sampling = dict(temperature=req.temperature, top_p=req.top_p, top_k=req.top_k)
    return render(req.input, req.language, req.response_format, req.stream,
                  voice=req.voice, normalize=req.normalize, sampling=sampling)


@app.post("/v1/audio/clone")
def clone(
    input: str = Form(..., max_length=5000),
    language: str = Form("en"),
    ref_text: str = Form(...),
    ref_language: str = Form("en"),
    ref_audio: UploadFile = File(...),
    response_format: str = Form("wav", pattern="^(wav|pcm)$"),
    normalize: bool = Form(True),
):
    check(input, language, None)
    check(ref_text, ref_language, None)
    with tempfile.NamedTemporaryFile(suffix=Path(ref_audio.filename or "").suffix or ".wav") as f:
        f.write(ref_audio.file.read())
        f.flush()
        # Not streamed: the temp file must outlive generation.
        return render(input, language, response_format, False, ref_audio=f.name,
                      ref_text=ref_text, ref_lang=ref_language, normalize=normalize)


@app.websocket("/waves/v1/tts/live")
async def tts_live(ws: WebSocket):
    """Smallest AI Waves-compatible streaming TTS.

    Point pipecat's SmallestTTSService at it with url="ws://host:port/waves/v1/tts/live".
    Request:  {"text", "voice_id", "language", "sample_rate", "output_format": "pcm", ...}
    Replies:  {"status": "chunk", "request_id", "data": {"audio": <b64 s16le>}}* then
              {"status": "complete", "request_id"} or {"status": "error", "request_id", "error"}.
    With "word_timestamps": true, {"status": "word_timestamp", "request_id", "data": {"word", "start", "end"}}
              messages (seconds, estimated) follow the chunks, before "complete".
    Ignored:  model, speed, session_id.
    """
    await ws.accept()
    try:
        while True:
            await _live_request(ws, await ws.receive_json())
    except WebSocketDisconnect:
        pass


async def _live_request(ws: WebSocket, msg: dict):
    rid = str(uuid.uuid4())
    text = str(msg.get("text") or "")
    lang = str(msg.get("language") or "en").split("-")[0].lower()  # "en-US" -> "en"
    voice = str(msg.get("voice_id") or "Ahana")
    try:
        rate = int(msg.get("sample_rate") or SAMPLE_RATE)
        if msg.get("output_format", "pcm") != "pcm":
            raise HTTPException(400, "only output_format=pcm is supported")
        if not 8000 <= rate <= 48000:
            raise HTTPException(400, "sample_rate must be 8000-48000")
        if text.strip():  # blank text is a keepalive: just complete
            check(text, lang, voice)

            def gen():
                with _lock:
                    for chunk in synth_chunks(text, lang, voice=voice, stream=True):
                        # shortcut: per-chunk resampling can click at chunk edges; use a stateful resampler if audible.
                        if rate != SAMPLE_RATE:
                            chunk = resample_poly(chunk, rate, SAMPLE_RATE)
                        yield to_pcm16(chunk)

            it = gen()
            n_bytes = 0
            try:
                async for pcm in iterate_in_threadpool(it):
                    n_bytes += len(pcm)
                    await ws.send_json({"status": "chunk", "request_id": rid,
                                        "data": {"audio": base64.b64encode(pcm).decode()}})
            finally:
                it.close()  # client gone or error: stop generating, release the lock
            if msg.get("word_timestamps"):
                # Sent after the audio: the total duration is only known once generation ends.
                for word, start, end in estimate_word_times(text, n_bytes / 2 / rate):
                    await ws.send_json({"status": "word_timestamp", "request_id": rid,
                                        "data": {"word": word, "start": start, "end": end}})
        await ws.send_json({"status": "complete", "request_id": rid})
    except WebSocketDisconnect:
        raise
    except HTTPException as e:
        await ws.send_json({"status": "error", "request_id": rid, "error": e.detail})
    except Exception as e:
        await ws.send_json({"status": "error", "request_id": rid, "error": str(e)})


def main():
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))


if __name__ == "__main__":
    main()
