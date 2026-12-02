"""What every backend shares: the request type, input checks and the backend factory.

A backend has:
    start() / stop()             lifecycle (start may block until the model is ready)
    health() -> (ok, dict)       readiness for /health
    session()                    async context manager, one per client connection; yields an object with
        synthesize(job)          async iterator of float32 mono chunks at 24 kHz; closing it early cancels the job
"""

from dataclasses import dataclass, field

from .config import Settings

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
_VOICE_NAMES = {v.lower(): v for v in VOICES}


class InvalidRequest(ValueError):
    """Bad input from the client (4xx), as opposed to an engine failure."""


class Unavailable(RuntimeError):
    """The engine can't take the request now (overloaded, not ready, upstream down)."""


@dataclass
class Job:
    text: str
    lang: str
    voice: str | None = "Ahana"
    ref_audio: str | None = None  # path to a reference clip, for cloning (mlx only)
    ref_text: str | None = None
    ref_lang: str | None = None
    normalize: bool = True
    stream: bool = True
    sampling: dict = field(default_factory=dict)  # temperature, top_p, top_k


def validate(text: str, lang: str, voice: str | None, max_chars: int, known_voices: bool = True) -> str | None:
    """Raise InvalidRequest on bad input; return the voice name to use.

    known_voices=False skips the voice check: maya3.server also has registered clones and checks it itself.
    """
    if not text.strip():
        raise InvalidRequest("text is empty")
    if len(text) > max_chars:
        raise InvalidRequest(f"text longer than {max_chars} characters")
    if lang not in LANGUAGES:
        raise InvalidRequest(f"language {lang!r} must be one of {list(LANGUAGES)}")
    if voice is None or not known_voices:
        return voice
    if voice.lower() not in _VOICE_NAMES:
        raise InvalidRequest(f"voice {voice!r} must be one of {VOICES}")
    return _VOICE_NAMES[voice.lower()]


def create_engine(settings: Settings):
    if settings.backend == "mlx":
        from .mlx_engine import MlxEngine

        return MlxEngine(settings)
    from .maya3_engine import Maya3Engine

    return Maya3Engine(settings)
