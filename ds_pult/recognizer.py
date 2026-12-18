"""Local wake phrase and music command state machine; PCM and recognition output stay in RAM."""

from __future__ import annotations

import json
import math
import sys
import time
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .protocol import MAX_QUERY_LENGTH

SAMPLE_RATE = 16_000
BYTES_PER_SECOND = 2 * SAMPLE_RATE
MAX_UTTERANCE_BYTES = 6 * BYTES_PER_SECOND
MAX_FRAME_BYTES = BYTES_PER_SECOND // 5
MIN_SPEECH_BYTES = BYTES_PER_SECOND // 8
RMS_FLOOR = 130
SILENCE_SECONDS = 0.45
Command = tuple[int, str, str | None]
PLAY_VERBS = frozenset({"включи", "вруби"})
SKIP_ALIASES = frozenset({("скипни",), ("поменяй", "трек")})


@dataclass
class _Utterance:
    last_loud: float
    started: float
    pcm: bytearray = field(default_factory=bytearray)
    loud_bytes: int = 0
    silent_bytes: int = 0
    overlong: bool = False


def _audible(pcm: bytes) -> bool:
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    return sum(sample * sample for sample in samples) >= len(samples) * RMS_FLOOR**2


class SpeechEngine:
    """Single-threaded consumer. Supply only authorized, per-speaker PCM."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        max_speakers: int = 8,
        window_seconds: float = 4.0,
        min_confidence: float = 0.70,
        wake_phrase: str = "музон слушай",
        skip_phrase: str = "скип",
        _clock: Callable[[], float] = time.monotonic,
        _decode: Callable[[bytes, bool], dict] | None = None,
    ):
        if not 1 <= max_speakers <= 32:
            raise ValueError("max_speakers must be in [1, 32]")
        if not 1 <= window_seconds <= 10 or not 0 < min_confidence <= 1:
            raise ValueError("invalid recognition timeout or confidence threshold")
        self._wake = tuple(wake_phrase.lower().split())
        self._skip = tuple(skip_phrase.lower().split())
        if not self._wake or not self._skip or not all(
            word.isalpha() for word in self._wake + self._skip
        ):
            raise ValueError("wake and skip phrases must contain ordinary words")
        self._clock = _clock
        self._max_speakers = max_speakers
        self._window = window_seconds
        self._confidence = min_confidence
        self._utterances: dict[int, _Utterance] = {}
        self._armed: tuple[int, float] | None = None
        self._decode = _decode if _decode is not None else self._vosk_decoder(model_path)

    def _vosk_decoder(self, model_path: str | Path) -> Callable[[bytes, bool], dict]:
        from vosk import KaldiRecognizer, Model, SetLogLevel

        path = Path(model_path)
        if not path.is_dir():
            raise ValueError("Vosk model path must point to an extracted local directory")
        SetLogLevel(-1)
        model = Model(model_path=str(path))
        absent = {
            word for word in (*self._wake, *self._skip, *PLAY_VERBS, "дальше")
            if model.vosk_model_find_word(word) < 0
        }
        if absent:
            raise ValueError("words absent from the Vosk model: " + ", ".join(sorted(absent)))
        # A forced grammar can turn negated or unrelated speech into a command.
        # Full-dictionary recognition leaves the command and its text unconstrained;
        # the small allowlist is applied only to the finished transcript.
        recognizer = KaldiRecognizer(model, SAMPLE_RATE)
        recognizer.SetWords(True)

        def decode(pcm: bytes, _armed: bool) -> dict:
            # Keep the shared model alive until the decoder is dropped.
            assert model is not None
            recognizer.Reset()
            recognizer.AcceptWaveform(pcm)
            return json.loads(recognizer.FinalResult())

        return decode

    def reset(self, user_id: int | None = None) -> None:
        if user_id is None:
            self._utterances.clear()
        else:
            self._utterances.pop(user_id, None)
        if self._armed and (user_id is None or self._armed[0] == user_id):
            self._armed = None

    def _expire(self, now: float) -> None:
        if self._armed is None:
            return
        user_id, start_deadline = self._armed
        if now < start_deadline:
            return
        current = self._utterances.get(user_id)
        if current and current.started < start_deadline:
            # Starting in time is enough; the title can finish after the start
            # window. Bound wall-clock time as well as buffered PCM size.
            capture_time = MAX_UTTERANCE_BYTES / BYTES_PER_SECOND
            if now <= current.started + capture_time + SILENCE_SECONDS:
                return
        self.reset(user_id)

    def _finish(self, user_id: int) -> list[Command]:
        utterance = self._utterances.pop(user_id)
        if self._armed and self._armed[0] != user_id:
            return []
        if utterance.overlong or utterance.loud_bytes < MIN_SPEECH_BYTES:
            return []
        result = self._decode(bytes(utterance.pcm), self._armed is not None)
        transcript = result.get("text", "").strip()
        words = tuple(transcript.split())
        details = result.get("result") or []
        if not words or "[unk]" in words or tuple(item.get("word") for item in details) != words:
            return []
        confidences = [item.get("conf") for item in details]
        if any(
            not isinstance(conf, (float, int))
            or not math.isfinite(conf)
            or conf < self._confidence
            or conf > 1
            for conf in confidences
        ):
            return []
        wake_count = len(self._wake)
        has_wake = words[:wake_count] == self._wake
        if has_wake and len(words) == wake_count:
            self._utterances.clear()
            self._armed = (user_id, self._clock() + self._window)
            return []
        if not has_wake and self._armed is None:
            return []
        consumed = wake_count if has_wake else 0
        command_words = words[consumed:]
        if command_words == self._skip or command_words in SKIP_ALIASES:
            self.reset()
            return [(user_id, "skip", None)]
        if command_words == ("дальше",):
            self.reset()
            return [(user_id, "playlist_next", None)]
        if len(command_words) >= 2 and command_words[0] in PLAY_VERBS:
            query = transcript.split(maxsplit=consumed + 1)[-1]
            if len(query) <= MAX_QUERY_LENGTH:
                self.reset()
                return [(user_id, "play", query)]
        return []

    def tick(self) -> list[Command]:
        now = self._clock()
        self._expire(now)
        events: list[Command] = []
        # If both finalizations are due, the first completed stream wins.
        for user_id, utterance in sorted(
            self._utterances.items(), key=lambda item: item[1].last_loud
        ):
            if user_id in self._utterances and now - utterance.last_loud >= SILENCE_SECONDS:
                events.extend(self._finish(user_id))
        return events

    def feed(self, user_id: int, pcm: bytes) -> list[Command]:
        # Called with 16-bit mono 16 kHz PCM from the voice adapter.
        events = self.tick()
        if self._armed and self._armed[0] != user_id:
            return events
        if not pcm or len(pcm) % 2 or len(pcm) > MAX_FRAME_BYTES:
            return events
        now = self._clock()
        loud = _audible(pcm)
        utterance = self._utterances.get(user_id)
        if utterance is None:
            if not loud or len(self._utterances) >= self._max_speakers:
                return events
            utterance = _Utterance(last_loud=now, started=now)
            self._utterances[user_id] = utterance
        if loud:
            utterance.last_loud = now
            utterance.loud_bytes += len(pcm)
            utterance.silent_bytes = 0
        else:
            utterance.silent_bytes += len(pcm)
        if not utterance.overlong:
            if len(utterance.pcm) + len(pcm) <= MAX_UTTERANCE_BYTES:
                utterance.pcm.extend(pcm)
            else:
                utterance.pcm.clear()
                utterance.overlong = True
        if utterance.silent_bytes >= BYTES_PER_SECOND * SILENCE_SECONDS:
            events.extend(self._finish(user_id, now))
        return events

