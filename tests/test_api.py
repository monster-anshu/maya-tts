"""Fast checks that need no model download: validation and audio encoding."""
import numpy as np
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)


def test_voices():
    d = client.get("/v1/voices").json()
    assert "Ahana" in d["voices"] and "hi" in d["languages"]


def test_rejects_bad_input():
    for body in ({"input": " ", "language": "en"}, {"input": "hi", "language": "zz"},
                 {"input": "hi", "voice": "Nobody"}, {"input": "hi", "response_format": "mp3"}):
        assert client.post("/v1/audio/speech", json=body).status_code in (400, 422), body


def test_pcm16_clips():
    assert main.to_pcm16(np.array([2.0, -2.0], dtype=np.float32)) == np.array([32767, -32767], "<i2").tobytes()


def test_ws_validation_and_keepalive():
    with client.websocket_connect("/waves/v1/tts/live") as ws:
        ws.send_json({"text": " ", "voice_id": "Ahana", "language": "en"})
        assert ws.receive_json()["status"] == "complete"
        ws.send_json({"text": "hi", "voice_id": "Nobody", "language": "en"})
        assert ws.receive_json()["status"] == "error"
        ws.send_json({"text": "hi", "voice_id": "Ahana", "output_format": "mp3"})
        assert ws.receive_json()["status"] == "error"


def test_word_times_cover_duration_in_order():
    times = main.estimate_word_times("Hello there, [laughs] नमस्ते!", 2.0)
    assert [w for w, _, _ in times] == ["Hello", "there,", "[laughs]", "नमस्ते!"]
    assert times[0][1] == 0 and all(s < e for _, s, e in times)
    assert all(a[2] <= b[1] for a, b in zip(times, times[1:]))
    assert times[-1][2] <= 2.0
