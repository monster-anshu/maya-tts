"""Service tests with a fake model: no download, run in well under a second."""

import base64
import time

import numpy as np
import pytest
import soxr
from fastapi.testclient import TestClient

from maya_tts import audio, config, mlx_engine
from maya_tts.app import app

CHUNK = np.full(7680, 0.1, np.float32)  # 0.32 s at 24 kHz, like mlx-audio's stream chunks


@pytest.fixture
def client(monkeypatch):
    def fake_generate(self, job):
        if job.text == "boom":
            raise ValueError("bad sampling params")
        for _ in range(5 if job.text != "long" else 200):
            time.sleep(0.005)
            yield CHUNK

    monkeypatch.setattr(config.settings, "backend", "mlx")
    monkeypatch.setattr(mlx_engine.MlxEngine, "_load", lambda self: object())
    monkeypatch.setattr(mlx_engine.MlxEngine, "_generate", fake_generate)
    with TestClient(app) as c:
        yield c


def ws_request(ws, **msg):
    ws.send_json({"voice_id": "ahana", "language": "en", **msg})
    replies = []
    while True:
        replies.append(ws.receive_json())
        if replies[-1]["status"] in ("complete", "error"):
            return replies


def pcm_seconds(replies, rate):
    return sum(len(base64.b64decode(r["data"]["audio"])) for r in replies if r["status"] == "chunk") / 2 / rate


def test_health_and_voices(client):
    assert client.get("/health").json()["ready"] is True
    d = client.get("/v1/voices").json()
    assert "Ahana" in d["voices"] and "hi" in d["languages"]


def test_http_rejects_bad_input(client):
    for body in ({"input": " ", "language": "en"}, {"input": "hi", "language": "zz"},
                 {"input": "hi", "voice": "Nobody"}, {"input": "hi", "response_format": "mp3"}):
        assert client.post("/v1/audio/speech", json=body).status_code in (400, 422), body


def test_http_speech_wav(client):
    r = client.post("/v1/audio/speech", json={"input": "hello"})
    assert r.status_code == 200 and r.content[:4] == b"RIFF"


def test_ws_stream_resample_and_word_timestamps(client):
    with client.websocket_connect("/waves/v1/tts/live") as ws:
        replies = ws_request(ws, text="Hello there friend", sample_rate=16000, word_timestamps=True)
    statuses = [r["status"] for r in replies]
    assert statuses[-1] == "complete" and statuses.count("word_timestamp") == 3
    assert len({r["request_id"] for r in replies}) == 1
    assert abs(pcm_seconds(replies, 16000) - 1.6) < 0.01  # 5 x 0.32 s, resampler fully flushed


def test_speed_stretches_audio_and_word_times(client):
    with client.websocket_connect("/waves/v1/tts/live") as ws:
        replies = ws_request(ws, text="Hello there friend", sample_rate=16000, speed=1.6, word_timestamps=True)
        assert ws_request(ws, text="hi", speed=3)[-1]["error"] == "speed must be 0.5-2.0"
    assert abs(pcm_seconds(replies, 16000) - 1.0) < 0.05  # 1.6 s of audio at 1.6x
    assert replies[-2]["data"]["end"] <= 1.0
    r = client.post("/v1/audio/speech", json={"input": "hello", "response_format": "pcm", "speed": 0.8})
    assert abs(len(r.content) / 2 / 24000 - 2.0) < 0.05  # 1.6 s at 0.8x


def test_ws_errors_and_keepalive(client):
    with client.websocket_connect("/waves/v1/tts/live") as ws:
        assert ws_request(ws, text=" ")[-1]["status"] == "complete"
        assert "Nobody" in ws_request(ws, text="hi", voice_id="Nobody")[-1]["error"]
        assert ws_request(ws, text="hi", output_format="mp3")[-1]["status"] == "error"
        assert ws_request(ws, text="hi", language="e")[-1]["status"] == "error"
        assert ws_request(ws, text="boom")[-1]["error"] == "bad sampling params"
        ws.send_text("not json")
        assert ws.receive_json()["status"] == "error"
        assert ws_request(ws, text="still works")[-1]["status"] == "complete"


def test_ws_prebuffer_merges_first_chunks(client, monkeypatch):
    monkeypatch.setattr(config.settings, "prebuffer_ms", 600)
    with client.websocket_connect("/waves/v1/tts/live") as ws:
        replies = ws_request(ws, text="hello")
    chunks = [r for r in replies if r["status"] == "chunk"]
    assert len(base64.b64decode(chunks[0]["data"]["audio"])) == 2 * 7680 * 2  # two chunks held back
    assert abs(pcm_seconds(replies, 24000) - 1.6) < 0.01


def test_ws_pipelined_requests_reply_in_order(client):
    with client.websocket_connect("/waves/v1/tts/live") as ws:
        for text in ("one", "two", "three"):
            ws.send_json({"text": text, "voice_id": "Ahana", "language": "en"})
        ids, done = [], 0
        while done < 3:
            m = ws.receive_json()
            if not ids or ids[-1] != m["request_id"]:
                ids.append(m["request_id"])
            done += m["status"] == "complete"
    assert len(ids) == 3  # each request's messages are contiguous, never interleaved


def test_ws_hangup_cancels_generation(client):
    with client.websocket_connect("/waves/v1/tts/live") as ws:
        ws.send_json({"text": "long", "voice_id": "Ahana", "language": "en"})
        ws.receive_json()  # first chunk, then hang up mid-request
    t0 = time.time()
    with client.websocket_connect("/waves/v1/tts/live") as ws:  # single worker must be free again
        assert ws_request(ws, text="next")[-1]["status"] == "complete"
    assert time.time() - t0 < 0.5  # "long" would take 1 s if it kept running


def test_auth(client, monkeypatch):
    monkeypatch.setattr(config.settings, "api_key", "s3cret")
    assert client.get("/v1/voices").status_code == 401
    assert client.get("/v1/voices", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    with pytest.raises(Exception):
        with client.websocket_connect("/waves/v1/tts/live") as ws:
            ws.receive_json()
    with client.websocket_connect("/waves/v1/tts/live", headers={"Authorization": "Bearer s3cret"}) as ws:
        assert ws_request(ws, text=" ")[-1]["status"] == "complete"


def test_streaming_resampler_matches_one_shot():
    x = np.sin(np.arange(24000 * 2) * 2 * np.pi * 440 / 24000).astype(np.float32)
    r = audio.Resampler(16000)
    streamed = np.concatenate([r(c) for c in np.split(x, 10)] + [r(np.zeros(0, np.float32), last=True)])
    whole = soxr.resample(x, 24000, 16000)
    assert len(streamed) == len(whole) and np.abs(streamed - whole).max() < 1e-3


def test_pcm16_clips():
    assert audio.to_pcm16(np.array([2.0, -2.0], np.float32)) == np.array([32767, -32768], "<i2").tobytes()


def test_word_times_cover_duration_in_order():
    times = audio.estimate_word_times("Hello there, [laughs] नमस्ते!", 2.0)
    assert [w for w, _, _ in times] == ["Hello", "there,", "[laughs]", "नमस्ते!"]
    assert times[0][1] == 0 and all(s < e for _, s, e in times)
    assert all(a[2] <= b[1] for a, b in zip(times, times[1:]))
    assert times[-1][2] <= 2.0
