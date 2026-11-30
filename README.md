# maya-tts

Inference API and web playground for [Maya2](https://huggingface.co/maya-research/maya2-native): 20 voices, 12 Indian languages, voice cloning.

## Run (Apple Silicon, MLX 8-bit)

```bash
uv sync
uv run main.py          # http://127.0.0.1:8000 (playground)
```

The first request downloads `aruntemme/maya2-native-mlx-8bit` (~3.3 GB).

## Run (Linux + NVIDIA CUDA, full model)

The `maya3` engine needs Python 3.10–3.12 and CUDA 12.8, so use a separate environment:

```bash
pip install "maya3[server] @ git+https://github.com/MayaResearch/maya2-native" \
  --extra-index-url https://download.pytorch.org/whl/cu128
pip install fastapi uvicorn soundfile numpy python-multipart
MAYA_BACKEND=torch python main.py
```

Env vars: `MAYA_BACKEND` (`mlx` | `torch`), `MAYA_MODEL`, `HOST`, `PORT`.

## API

| Method | Path | Notes |
|---|---|---|
| GET | `/` | Playground |
| GET | `/health` | Backend, model, loaded flag |
| GET | `/v1/voices` | Voices, languages, emotion tags |
| POST | `/v1/audio/speech` | JSON; returns WAV, or raw PCM |
| POST | `/v1/audio/clone` | Multipart with a 3–10 s reference clip |

```bash
curl -X POST localhost:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"नमस्ते, आपका ऑर्डर कल पहुँच जाएगा।","language":"hi","voice":"Ritvik"}' -o out.wav

# Streaming: chunked s16le PCM, 24 kHz mono
curl -N -X POST localhost:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Hello there","language":"en","voice":"Ahana","stream":true}' -o out.pcm

curl -X POST localhost:8000/v1/audio/clone -F input="Hello" -F language=en \
  -F ref_audio=@ref.wav -F ref_text="exact transcript" -F ref_language=en -o clone.wav
```

`/v1/audio/speech` fields: `input`, `voice`, `language`, `response_format` (`wav`|`pcm`), `stream`, `normalize`, and the MLX-only `temperature`, `top_p` and `top_k`.

### WebSocket (Smallest AI Waves-compatible)

`WS /waves/v1/tts/live` uses the same message format as Smallest AI's live TTS API, so pipecat's `SmallestTTSService` can use it unchanged:

```python
tts = SmallestTTSService(
    api_key="unused",
    url="ws://127.0.0.1:8000/waves/v1/tts/live",
    word_timestamps=True,  # estimated per-word times; see below
    settings=SmallestTTSService.Settings(voice="Ahana", language=Language.HI),
)
```

- Request: `{"text", "voice_id", "language", "sample_rate", "output_format": "pcm", "word_timestamps"}`. The server ignores `model`, `speed` and `session_id`.
- Replies: one or more `{"status":"chunk","request_id","data":{"audio":"<base64 s16le>"}}`, then `{"status":"complete","request_id"}`. On failure it sends `{"status":"error","request_id","error"}` instead.
- With `word_timestamps: true`, `{"status":"word_timestamp","request_id","data":{"word","start","end"}}` messages (in seconds) arrive after the chunks and before `complete`. They are estimates: the audio length is split across the words by character count.
- Audio is resampled from 24 kHz to `sample_rate` (8000–48000).
- Blank text acts as a keepalive and gets an immediate `complete`.
- Closing the socket stops generation.

Emotion tags in text (best effort): `[laughs] [sighs] [whispers] [sad] [excited]`.

Requests run one at a time. The API has no authentication, so keep it on localhost.

## Test

```bash
uv run pytest -q
```
