"""Apple Silicon backend: Maya2 8-bit MLX weights run in-process via mlx-audio (development use).

Generation runs on one dedicated worker thread, never on the event loop. The worker keeps
generating while the event loop sends earlier chunks, and closing a stream stops its job.
"""

import asyncio
import contextlib
import logging
import queue
import threading
from collections.abc import AsyncIterator, Iterator

import numpy as np

from .config import Settings
from .engine import InvalidRequest, Job, Unavailable

log = logging.getLogger("maya_tts.mlx")
_DONE = object()


class MlxEngine:
    known_voices = True  # only the built-in voices; no registry
    supports_clone = True

    def __init__(self, settings: Settings):
        self.settings = settings
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self._model = None
        self._jobs: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None

    async def start(self) -> None:
        self._thread = threading.Thread(target=self._worker, name="maya-mlx", daemon=True)
        self._thread.start()
        await asyncio.to_thread(self.ready.wait)
        if self.error:
            raise RuntimeError(f"model failed to load: {self.error}") from self.error

    async def stop(self) -> None:
        self._jobs.put(None)

    async def health(self) -> tuple[bool, dict]:
        ok = self.ready.is_set() and not self.error
        return ok, {"backend": "mlx", "model": self.settings.mlx_model}

    @contextlib.asynccontextmanager
    async def session(self):
        yield self  # one model for everyone: nothing per connection

    # -- worker thread ---------------------------------------------------------

    def _load(self):
        from mlx_audio.tts.utils import load

        log.info("loading %s", self.settings.mlx_model)
        return load(self.settings.mlx_model)

    def _worker(self) -> None:
        # MLX state is per thread, so the model is loaded on the thread that runs it.
        try:
            self._model = self._load()
            if self.settings.warmup:
                for _ in self._generate(Job("Hello.", "en", stream=False)):
                    pass
            log.info("model ready")
        except BaseException as e:  # surfaced by start()
            log.exception("model load failed")
            self.error = e
        finally:
            self.ready.set()
        while (item := self._jobs.get()) is not None:
            job, emit, cancelled = item
            if cancelled.is_set():  # client left while the job was queued
                continue
            try:
                for chunk in self._generate(job):
                    if cancelled.is_set():
                        break
                    emit(chunk)
                emit(_DONE)
            except BaseException as e:
                emit(e)

    def _generate(self, job: Job) -> Iterator[np.ndarray]:
        kwargs = dict(lang_code=job.lang, normalize=job.normalize, stream=job.stream, **job.sampling)
        if job.ref_audio:
            kwargs.update(ref_audio=job.ref_audio, ref_text=job.ref_text, ref_lang=job.ref_lang or job.lang)
        else:
            kwargs["voice"] = job.voice
        gen = self._model.generate(job.text, **kwargs)
        try:
            for r in gen:
                yield np.asarray(r.audio, dtype=np.float32)
        finally:
            gen.close()  # runs mlx-audio's decoder cleanup on cancel

    # -- event loop side -------------------------------------------------------

    async def synthesize(self, job: Job) -> AsyncIterator[np.ndarray]:
        if not self.ready.is_set() or self.error:
            raise Unavailable("model not ready")
        loop = asyncio.get_running_loop()
        out: asyncio.Queue = asyncio.Queue()
        cancelled = threading.Event()

        def emit(item):
            try:
                loop.call_soon_threadsafe(out.put_nowait, item)
            except RuntimeError:  # event loop closed during shutdown
                cancelled.set()

        self._jobs.put((job, emit, cancelled))
        try:
            while (item := await out.get()) is not _DONE:
                if isinstance(item, BaseException):
                    if isinstance(item, ValueError):  # mlx-audio input checks
                        raise InvalidRequest(str(item)) from item
                    raise item
                yield item
        finally:
            cancelled.set()
