# Maya2 TTS Service: Design, API and Production Guide

Dec 2, 2026 · @Himanshu Gunwant

## Overview

`maya-tts` is a streaming text-to-speech service for Maya2 whose main interface is a Smallest AI-compatible WebSocket, so pipecat's `SmallestTTSService` uses it unchanged. It has 20 voices, 12 Indian languages (`as bn en gu hi kn ml mr or pa ta te`), voice cloning and inline emotion tags (`[laughs] [sighs] [whispers] [sad] [excited]`).

It serves two builds of one model:

| Model | Where it runs | Role |
| --- | --- | --- |
| [maya-research/maya2-native](https://huggingface.co/maya-research/maya2-native) | NVIDIA GPU, through the official `maya3` engine server | Production |
| [aruntemme/maya2-native-mlx-8bit](https://huggingface.co/aruntemme/maya2-native-mlx-8bit) | Apple Silicon, in-process with `mlx-audio` | Development |

The model is a Qwen3-1.7B backbone plus a 555M depth decoder. It predicts 32 Mimi codebooks at 12.5 frames/s (one 80 ms frame per step). Output is 24 kHz mono, sent as signed 16-bit PCM.

**Backend auto-detection.** With `MAYA_BACKEND=auto` (the default), Apple Silicon (`darwin` + `arm64`) uses `mlx`. Every other machine uses `maya3`. On a GPU this service generates nothing itself: it translates the Smallest protocol to `maya3.server`'s WebSocket, which does batching, admission control and cancellation.

&#91;embedded content: service architecture · 1 client, 1 adapter, 2 backends\]

`MAYA_BACKEND=auto` picks the lower path on a Mac and the upper path everywhere else; the adapter is the same in both.

## Running it

### NVIDIA GPU (production)

1. Start the engine. It needs Python 3.10–3.12 and a CUDA 12.8 driver (torch 2.8.0+cu128), so give it its own environment:

```bash
git clone https://github.com/MayaResearch/maya2-native maya3 && cd maya3
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[server]" --extra-index-url https://download.pytorch.org/whl/cu128
python -m maya3.server --ckpt maya-research/maya2-native --host 127.0.0.1 --port 8080 \
  --max-seats 224 --busy-frac 0.6 --ws-max-contexts 8
```

2. Wait for `GET :8080/health` to return 200 (it answers 503 while the model loads and warms up).
3. Start the adapter (this repo):

```bash
uv sync
MAYA3_URL=ws://127.0.0.1:8080/v1/tts/stream MAYA_WORKERS=4 HOST=0.0.0.0 MAYA_API_KEY=... uv run main.py
```

Size `--max-seats` to the GPU's memory (engine's `docs/ENGINE.md`, bf16 backbone, fp16 depth, 2048 KV tokens per seat):

| max\_seats | Steady GPU memory | Peak during load |
| --- | --- | --- |
| 1 | 7.7 GB | 9.2 GB |
| 8 | 9.7 GB | 10.9 GB |
| 16 | 11.7 GB | 12.8 GB |
| 32 | 15.8 GB | 16.5 GB |

Keep `maya3.server` bound to 127.0.0.1: it has no authentication. Clients reach only the adapter, protected by `MAYA_API_KEY`.

### Apple Silicon (development)

```bash
uv sync
uv run main.py          # http://127.0.0.1:8000 (playground)
```

The first start downloads the 8-bit MLX weights (\~3.3 GB). The server loads and warms the model before it accepts traffic. All connections share one model, one generation at a time.

### Configuration (env vars)

| Var | Default | Meaning |
| --- | --- | --- |
| `MAYA_BACKEND` | `auto` | `auto`, `mlx` or `maya3` |
| `MAYA3_URL` | `ws://127.0.0.1:8080/v1/tts/stream` | maya3.server WebSocket (maya3 backend) |
| `MAYA_MLX_MODEL` | `aruntemme/maya2-native-mlx-8bit` | MLX weights (mlx backend) |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Bind address |
| `MAYA_WORKERS` | `1` | Adapter processes (maya3 only; the adapter keeps no state) |
| `MAYA_API_KEY` | unset | When set, every API and WebSocket call needs `Authorization: Bearer <key>`; the playground takes `/?key=<key>` |
| `MAYA_MAX_INFLIGHT` | `4` | Requests per WebSocket generated ahead of the one being sent; keep ≤ maya3's `--ws-max-contexts` |
| `MAYA_PREBUFFER_MS` | `0` | Audio held back before a request's first chunk; smooths stalls on barely-real-time hardware, adds that much latency |
| `MAYA_MAX_CHARS` | `4000` | Longest accepted text (maya3.server's own limit) |
| `MAYA_WARMUP` | `1` | Run one generation at startup (mlx) |

### Project layout

| Path | Role |
| --- | --- |
| `main.py` | Entry point (uvicorn); runs `MAYA_WORKERS` processes on maya3, 1 on mlx |
| `maya_tts/config.py` | Settings from env, backend auto-detection |
| `maya_tts/engine.py` | Shared `Job` type, input checks, backend factory |
| `maya_tts/maya3_engine.py` | GPU backend: client of maya3.server's WebSocket |
| `maya_tts/mlx_engine.py` | Apple Silicon backend: in-process MLX on a dedicated thread |
| `maya_tts/ws.py` | Smallest-compatible WebSocket (pipelined, in-order replies) |
| `maya_tts/http.py` | REST endpoints and the playground |
| `maya_tts/audio.py` | PCM/WAV encoding, streaming resampler (soxr), word-time estimates |
| `maya_tts/auth.py` | Optional bearer-token check |
| `static/index.html` | Playground page |
| `tests/` | 17 tests with a fake model and a fake maya3.server |

## API reference

The WebSocket is the main interface; the HTTP endpoints serve tools, tests and the playground.

### HTTP

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/` | Playground: preset voices, cloning tab, emotion-tag buttons, sampling sliders, history with download |
| GET | `/health` | 200 when the backend is ready (maya3: proxies its `/health`), 503 otherwise |
| GET | `/v1/voices` | Voices, languages, emotion tags, sample rate |
| POST | `/v1/audio/speech` | JSON `input`, `voice`, `language`, `response_format` (`wav` or `pcm`), `stream`, `normalize`, optional `temperature` (0.1–1.5), `top_p`, `top_k` |
| POST | `/v1/audio/clone` | Multipart: `input`, `language`, `ref_audio` (3–10 s clip), `ref_text` (exact transcript), `ref_language`; mlx only, 501 on maya3 |

```bash
curl -X POST localhost:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"नमस्ते, आपका ऑर्डर कल पहुँच जाएगा।","language":"hi","voice":"Ritvik"}' -o out.wav
```

On the maya3 backend, cloned voices are registered on the engine (`POST :8080/v1/voices`) and then used by name as `voice` or `voice_id`.

### WebSocket: `WS /waves/v1/tts/live`

It speaks Smallest AI's Waves live-TTS message format.

| Direction | Message |
| --- | --- |
| Client → server | `{"text", "voice_id", "language", "sample_rate", "output_format": "pcm", "word_timestamps"}`; `model`, `speed`, `session_id` are ignored |
| Server → client | `{"status":"chunk","request_id","data":{"audio":"<base64 s16le>"}}`, repeated |
| Server → client | `{"status":"word_timestamp","request_id","data":{"word","start","end"}}`, only with `word_timestamps: true` |
| Server → client | `{"status":"complete","request_id"}` or `{"status":"error","request_id","error"}`, exactly one per request |

Behaviour:

- `language` accepts `en-US` style codes (cut to `en`); voice names are case-insensitive.
- Audio is resampled from 24 kHz to `sample_rate` (8000–48000 Hz) with a stateful soxr stream, so chunk boundaries don't click.
- Pipelined: each request starts generating on arrival (up to `MAYA_MAX_INFLIGHT` per socket). Replies go out strictly in request order, never interleaved.
- Closing the socket cancels everything in flight and frees the GPU seats or the MLX worker.
- Blank text is a keepalive and gets an immediate `complete`.
- Each request logs `ttfb` (including time queued behind earlier sentences), audio seconds and `rtf` (generation time ÷ audio length).

### pipecat integration

```python
tts = SmallestTTSService(
    api_key="<MAYA_API_KEY or unused>",
    url="ws://127.0.0.1:8000/waves/v1/tts/live",
    word_timestamps=True,
    settings=SmallestTTSService.Settings(voice="Ahana", language=Language.HI),
)
```

pipecat sends its key as `Authorization: Bearer <api_key>`, which is what `MAYA_API_KEY` checks.

## How maya3.server reaches 224 streams per GPU

Concurrency comes from the engine, not the socket code: every 80 ms tick produces one frame for every active stream at once. Source: `maya3/server.py`, `maya3/engine.py` and `docs/ENGINE.md` in [MayaResearch/maya2-native](https://github.com/MayaResearch/maya2-native) (commit `c6b3768`, 27 Oct 2026).

### Engine (`maya3/engine.py`)

- **Continuous batching.** Up to `max_seats` generations share each GPU step; new requests join between ticks.
- **CUDA graphs** for every hot step: backbone, the 31-level depth decoder (fp16) and the one-frame Mimi decoder.
- **Cached voice prefix.** A voice's prompt prefix is constant, so its KV is computed once and copied into each new request's slot. Only the target text is prefilled, inside the same graphed step as the decode rows, so the first frame comes out in the admission tick.
- **One device-to-host copy and one sync per tick.**
- **Guards** (on by default): a duration cap (2.2 × expected duration + 1.2 s) and a loop guard that boosts end-of-speech on a stall.
- `generate`, `stream` and `astream` are thread- and asyncio-safe; concurrent calls are batched.

### Server WebSocket (`WS /v1/tts/stream`)

| Feature | How it works |
| --- | --- |
| Contexts | Up to 8 concurrent `speak` contexts per socket (`--ws-max-contexts`), each with a `context_id`; more gives `too_many_contexts` |
| Cancel | `{"type":"cancel","context_id"}`; closing the socket cancels all its contexts |
| Binary frames | `"binary": true` sends `uint32-LE len(context_id) \| context_id \| PCM s16le` instead of base64 JSON |
| Admission control | Refused with `overloaded` when more than `--max-pending` requests wait for first audio, or none arrives within `--queue-deadline-ms` (2000 ms default) |
| Send queue | Bounded at 64 messages per socket, 15 s send timeout, then the connection is dropped |
| Slow consumer | A stream more than `--ws-max-lag-s` (20 s) of audio behind is cancelled with `slow_consumer` |
| Coalescing | Queued audio is merged into chunks of up to 480 ms before sending |
| Normalisation | Inputs over 256 characters are normalised on a worker thread, off the event loop |
| Terminal message | Every `speak` gets exactly one `end` (with `ttfa_ms`, `audio_s`) or `error`, and no audio after it |

### Measured (one H100 NVL, bf16 backbone, fp16 depth, guards on)

| Metric | Value |
| --- | --- |
| Single stream: time to first audio / RTF | 14 ms / 0.137 (about 7× faster than real time) |
| One frame at batch 1 / 100 / 160 | 10.5 ms / 23.7 ms / 30 ms |
| 224 lanes, base64 frames | TTFA p99 137 ms, RTF p99 0.85, 0 stalls, 329 audio-s/s |
| 256 lanes, binary frames | TTFA p99 150 ms, RTF p99 0.92, 0 stalls, 348 audio-s/s |
| Streams at SLA (TTFA p99 ≤ 300 ms, 0 stalls) | 224 per H100; 48–96 per RTX 4090; about 16 per 16 GB card (estimate) |

Their 30-minute soak at 224 seats ran with `--busy-frac 0.6` and had 0 stalls.

### What this service reuses

The adapter opens one upstream socket per client socket, requests binary frames, maps each Smallest request to a new `context_id`, and sends `cancel` when a client stops early. Admission control, slow-consumer cancel, batching and voice registration all stay in maya3.server.

## WebSocket jitter: cause and fix

Pipelining removed the audible gaps: in a three-sentence test the player stalled 0–2 times (≤ 0.03 s) instead of 37 times (1.11 s). The root cause is hardware speed on the Mac, and the server made it worse.

### Root cause

On an Apple M4 with the 8-bit MLX model, one stream generates at about real time: RTF 1.00 in-process, 1.02–1.10 per sentence through the server. With no headroom, any pause starves the player. Three server issues added pauses:

1. Generation was pulled through `iterate_in_threadpool`, so the model sat idle while each chunk was being sent.
2. The next sentence started only after the previous one finished, so every sentence paid \~0.44 s of prefill as silence.
3. Per-chunk `resample_poly` could click at chunk boundaries at 8/16 kHz.

The Mimi decoder in mlx-audio is already stateful (`MimiStreamingDecoder`), so chunk seams from the codec were ruled out.

### Fixes

| Fix | Effect |
| --- | --- |
| Dedicated generation thread (MLX) feeding an asyncio queue | The model keeps generating while the event loop sends |
| Pipelining up to `MAYA_MAX_INFLIGHT` requests per socket, replies in order | The next sentence is ready when the current one ends |
| Stateful soxr resampler per request | No clicks at chunk boundaries |
| `MAYA_PREBUFFER_MS` (default 0) | Optional slack for barely-real-time hardware, at the cost of latency |
| Model load + warm-up at startup | First request TTFB no longer includes the \~3.8 s load |

### Measured (M4, three sentences sent back-to-back, simulated real-time player)

| Run | Sample rate | Audio | Stalls | Silence |
| --- | --- | --- | --- | --- |
| Before | 24 kHz | 13.28 s | 37 | 1.11 s |
| Before | 16 kHz | 13.84 s | 23 | 0.75 s |
| After | 24 kHz | 13.92 s | 0 | 0.00 s |
| After | 24 kHz | 13.20 s | 0 | 0.00 s |
| After | 16 kHz | 13.68 s | 2 | 0.03 s |

Time to first audio stayed at 0.43–0.47 s. On a GPU the problem largely disappears: maya3 runs at RTF 0.137 for one stream and ≤ 0.92 p99 at 256 streams.

## Word timestamps

Word timestamps are estimates, and their remaining issues are parked. Maya2 produces no word alignment, so the server divides each request's audio length across its words by character count (+1 per word for the gap after it).

- Sent only when the request has `word_timestamps: true`, as `{"status":"word_timestamp","request_id","data":{"word","start","end"}}` in seconds from the start of that request's audio.
- They follow the request's last audio chunk and come before `complete`, because the total length is known only then.
- Words are the original text (not the normalised form), so pipecat's LLM context matches what the LLM wrote.
- pipecat's `SmallestTTSService` offsets later requests of a turn by `request_id`, so it works unchanged with `word_timestamps=True`.

Limits:

- Times can drift by a few hundred ms: a word's length in letters is a rough guide to its spoken length.
- The first text frames arrive after playback has started, which matters if pipecat uses them to trim the bot's message after an interruption.

Upgrade path: run a CTC forced aligner (torchaudio `MMS_FA`, multilingual) on each finished request's audio for real word boundaries, at the cost of extra latency and compute per request.

## voice-bot-poc playground fixes

Priya's calls failed with `language must be one of [...]` because the server received the language `'e'`. The fixes are in `playground_agents.py`, not yet committed.

| Change | Why |
| --- | --- |
| `tts_language=[tts_config.language] if tts_config.language else None` | `tts_language` is an array field: a bare `"en"` was stored as `['e', 'n']`, and the first entry `'e'` was sent. With the default prompt the same bug sent `'h'` for Hindi. It affects every TTS provider in the playground. |
| Smallest TTS `api_url` set to `ws://127.0.0.1:8000/waves/v1/tts/live` | Points the Smallest integration at the local Maya2 server; the Acefone Smallest URL is kept as a comment. |
| `default_voice_id="Ahana"` instead of `"aashi"` | `aashi` is a Smallest voice; with the local URL the voice must be a Maya2 voice. |

Verified: `VoiceAgentVersions(tts_language='en').tts_language` is `['e', 'n']`, while the list form gives `'en'`. To return to real Smallest, swap the two URLs and set the voice back to `aashi`.

`factory/tts.py` needs no change: it builds `SmallestTTSService` with `word_timestamps=True`, and the server now sends estimated word timestamps.

## Production decisions

### Which framework on GPU?

Use the official `maya3` engine; it is built for this model's two-stage decoding.

| Option | Verdict | Reason |
| --- | --- | --- |
| `maya3` engine / `maya3.server` | Use | Continuous batching, CUDA graphs, admission control, cancellation; 224 streams per H100 measured |
| vLLM | Not first | Accelerates only the backbone; the 31-level depth decoder per 80 ms frame (6.5 of 10.5 ms per frame at batch 1) needs custom integration. Consider only if maya3 can't meet the call volume. |
| Hugging Face transformers | No | No batching or streaming for this model |
| VoxCPM2 | Not applicable | A different TTS model, not a way to serve Maya2; relevant only to compare models |

### Is a normalisation layer needed?

Keep the built-in normaliser on and add a thin domain layer upstream in pipecat. The built-in one (`normalize: true`, the default on both backends) turns numbers, currency, dates, times, OTPs and phone numbers into words in the request's language, and leaves inline `[tags]` untouched. maya3's version also handles URLs and e-mails and title-cases ALL-CAPS names.

Tested on the MLX build:

| Input | Output |
| --- | --- |
| `Rs. 1,250.50` (en) | one thousand two hundred fifty rupees fifty paise |
| `12/03/2025` (en) | twelve March two thousand twenty five |
| `9876543210` (en) | nine, eight, seven, … zero (digit by digit) |
| `3:30 PM` (en) | three thirty p m |
| `₹1,250` (hi) | एक हजार दो सौ पचास रुपये |
| `Dr.`, `KYC`, `EMI`, `&` (en) | unchanged |

The domain layer covers abbreviations, acronyms and brand names. voice-bot-poc already has the hooks: `text_transforms` in `factory/tts.py` and the pronunciation dictionary.

### Quantise for production?

No, not at first. The 8-bit build is MLX-only and won't run on a GPU. maya3 runs plain bf16 (fp16 depth decoder), and Maya Research states no quantisation is needed: the weights are 5.6 GB and an H100 hits 224 streams. Their H100 profile shows per-frame time dominated by many small sequential steps that CUDA graphs already address; quantisation is unlikely to help much (an expectation, not measured here). Consider FP8 only if you need more streams per GPU, and compare it with bf16 by listening and by ASR error rate on the output.

## Testing and known gaps

`uv run pytest -q` runs 17 tests in under a second, with a fake MLX model and a fake maya3.server that speaks the real protocol. They cover:

- input validation, keepalive, bad JSON and error replies on HTTP and WebSocket;
- resampling and the resampler matching a one-shot resample;
- in-order replies with pipelining, including one failed request among three;
- hang-up cancelling generation (MLX) and sending `cancel` upstream (maya3);
- the prebuffer, API-key auth, word-time estimates, and exact int16 round-trip of passthrough audio.

The MLX path was also run live on an M4 (results in the jitter section). The maya3 path has not run against a real GPU.

### Open items

- [ ] Run the maya3 backend on a GPU and load-test through the adapter with maya3's `maya3/bench/load_ws.py`, to measure the adapter's base64 re-encoding cost.
- [ ] Add a bounded send queue and send timeout per client socket: a slow client today makes audio pile up in adapter memory, and maya3's slow-consumer guard can't see it.
- [ ] Decide whether to proxy voice registration; `/v1/audio/clone` returns 501 on maya3, so clones go through `POST :8080/v1/voices`.
- [ ] Word timestamps: replace the estimate with forced alignment if the parked issues matter.
- [ ] Commit the voice-bot-poc `playground_agents.py` fixes.
- [ ] Add a domain normalisation layer in pipecat for abbreviations, acronyms and brand names.
