"""HTTP endpoints: OpenAI-style speech, voice cloning, metadata and the playground page."""

import tempfile
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .audio import SAMPLE_RATE, Stretcher, to_pcm16, to_wav
from .auth import require_auth
from .config import settings
from .engine import EMOTION_TAGS, LANGUAGES, VOICES, InvalidRequest, Job, Unavailable, validate

router = APIRouter()
api = APIRouter(dependencies=[Depends(require_auth)])
STATIC = Path(__file__).parent.parent / "static"


class SpeechRequest(BaseModel):
    input: str
    voice: str = "Ahana"
    language: str = "en"
    response_format: str = Field("wav", pattern="^(wav|pcm)$")
    stream: bool = False  # true: chunked raw s16le PCM, 24 kHz mono
    normalize: bool = True
    speed: float = Field(1.0, ge=0.5, le=2.0)  # pitch-preserving time-stretch; 1.0 = no processing
    # optional sampling overrides; unset = engine defaults
    temperature: float | None = Field(None, ge=0.1, le=1.5)
    top_p: float | None = Field(None, gt=0, le=1)
    top_k: int | None = Field(None, ge=1, le=2048)


@router.get("/", include_in_schema=False)
def playground():
    return FileResponse(STATIC / "index.html")


@router.get("/health")
async def health(request: Request):
    ok, body = await request.app.state.engine.health()
    return JSONResponse({"ready": ok, **body}, status_code=200 if ok else 503)


@api.get("/v1/voices")
def voices():
    return {"voices": VOICES, "languages": LANGUAGES, "emotion_tags": EMOTION_TAGS, "sample_rate": SAMPLE_RATE}


async def _render(request: Request, job: Job, fmt: str, speed: float = 1.0):
    engine = request.app.state.engine
    if job.stream:
        # shortcut: errors after the 200 header just end the stream; check input first, as speech() does.
        async def pcm():
            async with engine.session() as session:
                stretch = Stretcher(speed)
                async for chunk in session.synthesize(job):
                    yield to_pcm16(stretch(chunk))
                yield to_pcm16(stretch(np.zeros(0, np.float32), last=True))
        return StreamingResponse(pcm(), media_type="audio/pcm", headers={"X-Sample-Rate": str(SAMPLE_RATE)})
    try:
        async with engine.session() as session:
            audio = np.concatenate([c async for c in session.synthesize(job)])
    except InvalidRequest as e:
        raise HTTPException(400, str(e)) from e
    except Unavailable as e:
        raise HTTPException(503, str(e)) from e
    audio = Stretcher(speed)(audio, last=True)
    if fmt == "pcm":
        return Response(to_pcm16(audio), media_type="audio/pcm")
    return Response(to_wav(audio), media_type="audio/wav")


def _validate(request: Request, text, lang, voice):
    try:
        return validate(text, lang, voice, settings.max_chars, request.app.state.engine.known_voices)
    except InvalidRequest as e:
        raise HTTPException(400, str(e)) from e


@api.post("/v1/audio/speech")
async def speech(req: SpeechRequest, request: Request):
    voice = _validate(request, req.input, req.language, req.voice)
    sampling = {k: v for k, v in dict(temperature=req.temperature, top_p=req.top_p, top_k=req.top_k).items()
                if v is not None}  # unset: engine defaults
    job = Job(req.input, req.language, voice, normalize=req.normalize, stream=req.stream, sampling=sampling)
    return await _render(request, job, req.response_format, req.speed)


@api.post("/v1/audio/clone")
async def clone(
    request: Request,
    input: str = Form(...),
    language: str = Form("en"),
    ref_text: str = Form(...),
    ref_language: str = Form("en"),
    ref_audio: UploadFile = File(...),
    response_format: str = Form("wav", pattern="^(wav|pcm)$"),
    normalize: bool = Form(True),
):
    if not request.app.state.engine.supports_clone:
        raise HTTPException(501, "on the maya3 backend, register the voice with maya3.server's POST /v1/voices")
    _validate(request, input, language, None)
    _validate(request, ref_text, ref_language, None)
    with tempfile.NamedTemporaryFile(suffix=Path(ref_audio.filename or "").suffix or ".wav") as f:
        f.write(await ref_audio.read())
        f.flush()
        # Not streamed: the temp file must outlive generation.
        job = Job(input, language, None, ref_audio=f.name, ref_text=ref_text, ref_lang=ref_language,
                  normalize=normalize, stream=False)
        return await _render(request, job, response_format)
