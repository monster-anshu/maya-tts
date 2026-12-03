"""Audio encoding, streaming resampling and word-time estimation."""

import io

import numpy as np
import soundfile as sf
import soxr
from audiotsm import wsola
from audiotsm.io.array import ArrayReader, ArrayWriter

SAMPLE_RATE = 24000


def to_pcm16(audio: np.ndarray) -> bytes:
    # x32768 + round: exact inverse of the int16 / 32768 decode, so passthrough audio is bit-identical.
    return np.clip(np.round(audio * 32768), -32768, 32767).astype("<i2").tobytes()


def to_wav(audio: np.ndarray, rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class Resampler:
    """Stateful 24 kHz -> `rate` resampler: no clicks at chunk boundaries."""

    def __init__(self, rate: int):
        self._stream = soxr.ResampleStream(SAMPLE_RATE, rate, 1, dtype="float32") if rate != SAMPLE_RATE else None

    def __call__(self, chunk: np.ndarray, last: bool = False) -> np.ndarray:
        if self._stream is None:
            return chunk
        return self._stream.resample_chunk(chunk.astype(np.float32), last=last)


class Stretcher:
    """Stateful pitch-preserving tempo change (WSOLA). speed 1.0 is a passthrough with no cost."""

    def __init__(self, speed: float = 1.0):
        self._tsm = wsola(1, speed=speed) if speed != 1.0 else None

    def __call__(self, chunk: np.ndarray, last: bool = False) -> np.ndarray:
        if self._tsm is None:
            return chunk
        out = ArrayWriter(1)
        if last:  # pad two frames so flush emits the tail instead of dropping it
            chunk = np.concatenate([chunk, np.zeros(2048, np.float32)])
        self._tsm.run(ArrayReader(chunk.astype(np.float32)[None]), out, flush=False)
        if last:
            done = False
            while not done:
                _, done = self._tsm.flush_to(out)
        return out.data[0].astype(np.float32)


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
