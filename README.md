# maya-tts

Inference API and web playground for [Maya2](https://huggingface.co/maya-research/maya2-native): 20 voices, 12 Indian languages, voice cloning.

## Architecture

```
pipecat / clients ──WebSocket──▶  maya-tts adapter (this repo) ──▶ backend
                                                                   ├─ Apple Silicon: MLX 8-bit, in-process (dev)
                                                                   └─ NVIDIA GPU:   maya3.server (official engine)
```

`MAYA_BACKEND=auto` (the default) picks `mlx` on Apple Silicon and `maya3` everywhere else.

On a GPU, the official `maya3.server` does the heavy lifting, and this service only translates its client protocol to it. `maya3.server` provides:
- continuous batching with CUDA graphs (224 streams per H100 at TTFA p99 ≤ 300 ms with 0 stalls, by Maya Research's measurements);
- admission control (`--max-pending`, `--queue-deadline-ms`);
- slow-consumer and hang-up cancellation, and voice registration.

The adapter keeps no state, so it can run as several processes (`MAYA_WORKERS`).

## Run on an NVIDIA GPU (production)

1. Start the engine. It needs Python 3.10–3.12 and a CUDA 12.8 driver, so give it its own environment:

   ```bash
   git clone https://github.com/MayaResearch/maya2-native maya3 && cd maya3
   python3.12 -m venv .venv && . .venv/bin/activate
   pip install -e ".[server]" --extra-index-url https://download.pytorch.org/whl/cu128
   python -m maya3.server --ckpt maya-research/maya2-native --host 127.0.0.1 --port 8080 \
     --max-seats 224 --busy-frac 0.6 --ws-max-contexts 8
   ```

   For `--max-seats`, see the memory table in the engine's `docs/ENGINE.md`: about 16 GB of GPU memory runs 32 seats, and an H100 runs 224. Wait for `GET :8080/health` to return 200.

2. Start the adapter:

   ```bash
   uv sync
   MAYA3_URL=ws://127.0.0.1:8080/v1/tts/stream MAYA_WORKERS=4 HOST=0.0.0.0 MAYA_API_KEY=... uv run main.py
   ```

On this backend, voices registered with `maya3.server` (`POST :8080/v1/voices`) work as `voice_id`. `/v1/audio/clone` returns 501 here; register the voice instead.

Both processes use Python 3.12.

### Docker

The `Dockerfile` builds two images: `engine` (`maya3.server` on CUDA 12.8, pinned by `MAYA3_REF`) and `api` (this adapter, CPU only, the default target). The api image downloads no model; the engine downloads the weights (~5.6 GB) into `/models` on first start.

```bash
MAYA_API_KEY=... MAYA_MAX_SEATS=32 docker compose up -d --build   # needs nvidia-container-toolkit
```

Compose publishes only the adapter (port 8000); the engine stays on the internal network. Building on a Mac for GPU servers needs `--platform linux/amd64`:

```bash
docker buildx build --platform linux/amd64 --target engine -t <registry>/maya-engine:<tag> --push .
docker buildx build --platform linux/amd64 -t <registry>/maya-api:<tag> --push .
```

### Kubernetes

`k8s/` holds one file per component: the engine as a StatefulSet (one GPU and one model-cache PVC per pod, behind the `engine` Service), and the adapter as a Deployment with a PodDisruptionBudget. Set the image names in `engine-statefulset.yaml` and `api-deployment.yaml`, then:

```bash
kubectl apply -f k8s/namespace.yaml
kubectl -n maya-tts create secret generic maya-tts --from-literal=MAYA_API_KEY=...
kubectl apply -f k8s/
```

The cluster needs the NVIDIA device plugin. Your Ingress must pass WebSockets to the `maya-api` Service.

### RunPod (testing)

No image needed: start a pod from the PyTorch template with CUDA 12.8, clone both repos and run the two steps above in it. Set `HF_HOME=/workspace/hf` so the weights survive restarts, and expose only port 8000.

## Run on Apple Silicon (development)

```bash
uv sync
uv run main.py          # http://127.0.0.1:8000 (playground)
```

The first start downloads `aruntemme/maya2-native-mlx-8bit` (~3.3 GB). The model is loaded and warmed up before the server accepts traffic. On an M4 one stream generates at about real time (RTF ~1.0), and every request shares that one model.

## Configuration (env vars)

| Var | Default | Meaning |
|---|---|---|
| `MAYA_BACKEND` | `auto` | `auto`, `mlx` or `maya3` |
| `MAYA3_URL` | `ws://127.0.0.1:8080/v1/tts/stream` | maya3.server WebSocket (maya3 backend) |
| `MAYA_MLX_MODEL` | `aruntemme/maya2-native-mlx-8bit` | MLX weights (mlx backend) |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Bind address |
| `MAYA_WORKERS` | `1` | Adapter processes (maya3 backend only) |
| `MAYA_API_KEY` | unset | When set, every API and WebSocket call needs `Authorization: Bearer <key>`. The playground takes it as `/?key=<key>`. |
| `MAYA_MAX_INFLIGHT` | `4` | Requests per WebSocket generated ahead of the one being sent. Keep it ≤ maya3's `--ws-max-contexts`. |
| `MAYA_PREBUFFER_MS` | `0` | Audio held back before a request's first chunk. It smooths stalls on barely-real-time hardware but adds that much latency. |
| `MAYA_MAX_CHARS` | `4000` | Longest accepted text |
| `MAYA_WARMUP` | `1` | Run one generation at startup (mlx) |

## Layout

```
main.py                  entry point (uvicorn)
maya_tts/config.py       settings from env, backend auto-detection
maya_tts/engine.py       shared request type, input checks, backend factory
maya_tts/maya3_engine.py GPU backend: client of maya3.server's WebSocket
maya_tts/mlx_engine.py   Apple Silicon backend: in-process MLX on a dedicated thread
maya_tts/ws.py           streaming WebSocket endpoint (pipelined, in-order replies)
maya_tts/http.py         REST endpoints + playground
maya_tts/audio.py        PCM/WAV encoding, streaming resampler (soxr), word-time estimates
maya_tts/auth.py         optional bearer-token check
static/index.html        playground
Dockerfile               engine and api images
docker-compose.yml       engine + api on one GPU host
k8s/                     Kubernetes manifests
```

## API

| Method | Path | Notes |
|---|---|---|
| GET | `/` | Playground |
| GET | `/health` | 200 when the backend is ready (maya3: its `/health`), 503 otherwise |
| GET | `/v1/voices` | Voices, languages, emotion tags |
| POST | `/v1/audio/speech` | JSON; returns WAV, or raw PCM |
| POST | `/v1/audio/clone` | Multipart with a 3–10 s reference clip (mlx only) |

```bash
curl -X POST localhost:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"नमस्ते, आपका ऑर्डर कल पहुँच जाएगा।","language":"hi","voice":"Ritvik"}' -o out.wav

# Streaming: chunked s16le PCM, 24 kHz mono
curl -N -X POST localhost:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Hello there","language":"en","voice":"Ahana","stream":true}' -o out.pcm

curl -X POST localhost:8000/v1/audio/clone -F input="Hello" -F language=en \
  -F ref_audio=@ref.wav -F ref_text="exact transcript" -F ref_language=en -o clone.wav
```

`/v1/audio/speech` fields: `input`, `voice`, `language`, `response_format` (`wav`|`pcm`), `stream`, `normalize`, `speed` (0.5–2.0, default 1.0), and optional `temperature` (0.1–1.5), `top_p` and `top_k`. If you leave them out, the engine's defaults apply.

### WebSocket: `WS /v1/tts/live`

A JSON streaming protocol (below). pipecat's `SmallestTTSService` speaks the same message format, so it works as a client unchanged:

```python
tts = SmallestTTSService(
    api_key="unused",
    url="ws://127.0.0.1:8000/v1/tts/live",
    word_timestamps=True,  # estimated per-word times; see below
    settings=SmallestTTSService.Settings(voice="Ahana", language=Language.HI),
)
```

- Request: `{"text", "voice_id", "language", "sample_rate", "output_format": "pcm", "word_timestamps", "speed"}`. The server ignores `model` and `session_id`.
- `speed` (0.5–2.0) changes tempo with a pitch-preserving WSOLA time-stretch (audiotsm), since Maya2 has no native speed control. At 1.0 the stretch is skipped entirely, so it adds no cost.
- Replies: one or more `{"status":"chunk","request_id","data":{"audio":"<base64 s16le>"}}`, then `{"status":"complete","request_id"}`. On failure it sends `{"status":"error","request_id","error"}` instead.
- With `word_timestamps: true`, `{"status":"word_timestamp","request_id","data":{"word","start","end"}}` messages (in seconds) arrive after the chunks and before `complete`. They are estimates: the audio length is split across the words by character count.
- Audio is resampled from 24 kHz to `sample_rate` (8000–48000) with a streaming resampler, so chunk boundaries don't click.
- Blank text acts as a keepalive and gets an immediate `complete`.
- Pipelined: each request starts generating as soon as it arrives (up to `MAYA_MAX_INFLIGHT`), so the next sentence is ready when the current one ends. Replies still go out in request order, one request at a time. Closing the socket cancels everything in flight and frees the GPU seats.
- Each request logs its TTFB (including time queued behind earlier sentences), audio length and RTF (generation time ÷ audio length; above 1.0 the listener hears gaps).

Emotion tags in text (best effort): `[laughs] [sighs] [whispers] [sad] [excited]`.

Set `MAYA_API_KEY` before exposing the server beyond localhost. Keep `maya3.server` bound to 127.0.0.1: it has no authentication.

## Test

```bash
uv run pytest -q
```
