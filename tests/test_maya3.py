"""maya3 backend against a fake maya3.server speaking its WebSocket protocol."""

import asyncio
import base64
import json
import struct
import threading
import time
from http import HTTPStatus

import pytest
from fastapi.testclient import TestClient
from websockets.asyncio.server import serve

from maya_tts import config
from maya_tts.app import app

FRAME = b"\x01\x00" * 1920  # one 80 ms frame of s16le at 24 kHz


class FakeMaya3:
    def __init__(self):
        self.speaks, self.cancels = [], []
        self.loop = asyncio.new_event_loop()
        started = threading.Event()

        async def main():
            async with serve(self.handler, "127.0.0.1", 0, process_request=self.health) as server:
                self.port = server.sockets[0].getsockname()[1]
                started.set()
                await asyncio.Future()

        threading.Thread(target=self.loop.run_until_complete, args=(main(),), daemon=True).start()
        started.wait()

    def health(self, connection, request):
        if request.path == "/health":
            return connection.respond(HTTPStatus.OK, "{}\n")

    async def handler(self, ws):
        tasks = {}

        async def speak(m):
            cid = m["context_id"]
            if m["text"] == "bad":
                await ws.send(json.dumps({"type": "error", "context_id": cid, "code": "invalid_request", "error": "nope"}))
                return
            n = 200 if m["text"] == "long" else 3
            for _ in range(n):
                await asyncio.sleep(0.005)
                await ws.send(struct.pack("<I", len(cid)) + cid.encode() + FRAME)
            await ws.send(json.dumps({"type": "end", "context_id": cid, "reason": "aeos"}))

        async for raw in ws:
            m = json.loads(raw)
            if m["type"] == "speak":
                self.speaks.append(m)
                tasks[m["context_id"]] = asyncio.create_task(speak(m))
            elif m["type"] == "cancel":
                self.cancels.append(m["context_id"])
                tasks[m["context_id"]].cancel()


@pytest.fixture(scope="module")
def upstream():
    return FakeMaya3()


@pytest.fixture
def client(upstream, monkeypatch):
    upstream.speaks.clear(), upstream.cancels.clear()
    monkeypatch.setattr(config.settings, "backend", "maya3")
    monkeypatch.setattr(config.settings, "maya3_url", f"ws://127.0.0.1:{upstream.port}/v1/tts/stream")
    with TestClient(app) as c:
        yield c


def collect(ws, n):
    out, done = [], 0
    while done < n:
        out.append(ws.receive_json())
        done += out[-1]["status"] in ("complete", "error")
    return out


def test_health_proxies_upstream(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["backend"] == "maya3"


def test_stream_maps_protocol(client, upstream):
    with client.websocket_connect("/waves/v1/tts/live") as ws:
        ws.send_json({"text": "Hello there", "voice_id": "MyClone", "language": "hi-IN", "sample_rate": 24000})
        replies = collect(ws, 1)
    assert replies[-1]["status"] == "complete"
    audio = b"".join(base64.b64decode(r["data"]["audio"]) for r in replies if r["status"] == "chunk")
    assert audio == FRAME * 3  # binary upstream frames pass through unchanged at 24 kHz
    speak = upstream.speaks[0]
    assert (speak["voice"], speak["language"], speak["binary"]) == ("MyClone", "hi", True)  # clone ids pass through


def test_upstream_error_and_pipelining(client):
    with client.websocket_connect("/waves/v1/tts/live") as ws:
        for text in ("one", "bad", "three"):
            ws.send_json({"text": text, "voice_id": "Ahana", "language": "en"})
        replies = collect(ws, 3)
    terminals = [r for r in replies if r["status"] in ("complete", "error")]
    assert [t["status"] for t in terminals] == ["complete", "error", "complete"]
    assert terminals[1]["error"] == "nope"


def test_hangup_cancels_upstream_context(client, upstream):
    with client.websocket_connect("/waves/v1/tts/live") as ws:
        ws.send_json({"text": "long", "voice_id": "Ahana", "language": "en"})
        ws.receive_json()
    deadline = time.time() + 2
    while not upstream.cancels and time.time() < deadline:
        time.sleep(0.01)
    assert upstream.cancels == [upstream.speaks[0]["context_id"]]


def test_clone_endpoint_points_to_maya3(client):
    r = client.post("/v1/audio/clone", data={"input": "hi", "ref_text": "x"}, files={"ref_audio": ("a.wav", b"x")})
    assert r.status_code == 501
