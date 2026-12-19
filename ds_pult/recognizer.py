"""Local wake phrase and music command state machine; PCM and recognition output stay in RAM."""

from __future__ import annotations

import json
import math
import sys
import time
from array import array
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Callable

from .protocol import MAX_QUERY_LENGTH

SAMPLE_RATE = 16_000
BYTES_PER_SECOND = 2 * SAMPLE_RATE
MAX_UTTERANCE_BYTES = 6 * BYTES_PER_SECOND
MAX_FRAME_BYTES = BYTES_PER_SECOND // 5
MIN_SPEECH_BYTES = BYTES_PER_SECOND // 8
RMS_FLOOR = 130
SILENCE_SECONDS = 0.45
PRE_ROLL_BYTES = BYTES_PER_SECOND // 5  # 200 ms
POST_ROLL_BYTES = BYTES_PER_SECOND // 5
Command = tuple[int, str, str | None]
PLAY_VERBS = frozenset({"включи", "вруби", "поставь"})
CANCEL_WORDS = frozenset({("отмена",), ("нет",)})
SKIP_ALIASES = frozenset({("скипни",), ("поменяй", "трек")})
# Approved finite set of complete decoder outputs, not a fuzzy wake matcher.
_GIGAAM_SKIP_STEMS = (
    "чупеп", "чепеп", "чапеп", "чупец", "чупейп", "чупэп", "чюпеп", "чипеп", "чопеп",
    "чупип", "чупоп", "чупэпп", "чупепп", "чупейпп", "чупек", "чупет", "чупеб", "чупеф",
    "чупеш", "чупещ", "чупесп", "чупель", "чуеп", "чупе", "чуппеп",
)
_GIGAAM_WHOLE_SKIP_FORMS = frozenset(
    phrase
    for stem in _GIGAAM_SKIP_STEMS
    for phrase in ((stem, "скип"), (stem + "скип",), (stem, "скийп"), (stem + "скийп",))
) | frozenset({("чупецкип",), ("чу", "пеп", "скип")})
# Keep the existing canonical command on its original path and diagnostics.
_GIGAAM_WHOLE_SKIP_ALIASES = _GIGAAM_WHOLE_SKIP_FORMS - {("чупеп", "скип")}


@dataclass
class _Armed:
    user_id: int
    start_deadline: float
    pending_title: bool = False


@dataclass
class _Utterance:
    last_loud: float
    started: float
    pcm: bytearray = field(default_factory=bytearray)
    loud_bytes: int = 0
    silent_bytes: int = 0
    overlong: bool = False


def _audible(pcm: bytes, rms_floor: int) -> bool:
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    return sum(sample * sample for sample in samples) >= len(samples) * rms_floor**2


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
        decoder: Callable[[bytes, bool], dict] | None = None,
        rms_floor: int = RMS_FLOOR,
        _clock: Callable[[], float] = time.monotonic,
        _decode: Callable[[bytes, bool], dict] | None = None,
        _gigaam_whole_skip_aliases: bool = False,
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
        self._gigaam_whole_skip_aliases = (
            _gigaam_whole_skip_aliases is True and self._wake == ("чупеп",) and self._skip == ("скип",)
        )
        self._clock = _clock
        self._asr_diag = Counter()
        self._diag_lock = Lock()
        self._max_speakers = max_speakers
        self._window = window_seconds
        if not isinstance(rms_floor, int) or not 1 <= rms_floor <= 32768:
            raise ValueError("RMS floor must be within PCM range")
        self._rms_floor = rms_floor
        self._confidence = min_confidence
        self._utterances: dict[int, _Utterance] = {}
        self._preroll: dict[int, tuple[float, bytes]] = {}
        self._armed: _Armed | None = None
        if decoder is not None and _decode is not None:
            raise ValueError("supply only one decoder")
        self._decode = decoder or _decode or self._vosk_decoder(model_path)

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

    def _note(self, key: str) -> None:
        # Fixed stage labels only. This is called per utterance/decision, not per sample.
        with self._diag_lock:
            self._asr_diag[key] += 1

    def diagnostic_counts(self):
        with self._diag_lock:
            return dict(self._asr_diag)

    def reset(self, user_id: int | None = None) -> None:
        if user_id is None:
            self._utterances.clear()
            self._preroll.clear()
        else:
            self._utterances.pop(user_id, None)
            self._preroll.pop(user_id, None)
        if self._armed and (user_id is None or self._armed.user_id == user_id):
            self._armed = None

    def _arm(self, user_id: int, finalized_at: float, *, pending_title: bool = False) -> None:
        self.reset()
        self._armed = _Armed(user_id, finalized_at + self._window, pending_title)

    def is_loud(self, pcm: bytes) -> bool:
        return _audible(pcm, self._rms_floor)

    def _play(self, user_id: int, title: str) -> list[Command]:
        if not title or len(title) > MAX_QUERY_LENGTH:
            return []
        self.reset()
        return [(user_id, "play", title)]

    def _expire(self, now: float) -> None:
        if self._armed is None:
            return
        user_id, start_deadline = self._armed.user_id, self._armed.start_deadline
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

    def _finish(self, user_id: int, now: float, decode_guard) -> list[Command]:
        utterance = self._utterances.pop(user_id)
        finalized_at = min(now, utterance.last_loud + SILENCE_SECONDS)
        self._note("utterance_finalized")
        if self._armed and self._armed.user_id != user_id:
            self._note("other_speaker")
            return []
        if utterance.overlong or utterance.loud_bytes < MIN_SPEECH_BYTES:
            self._note("overlong" if utterance.overlong else "too_short")
            return []
        tail_bytes = utterance.silent_bytes
        if tail_bytes > POST_ROLL_BYTES:
            pcm = bytes(utterance.pcm[: len(utterance.pcm) - tail_bytes + POST_ROLL_BYTES])
        else:
            # Discord can stop sending silence packets after push-to-talk releases.
            pcm = bytes(utterance.pcm) + bytes(POST_ROLL_BYTES - tail_bytes)
        if decode_guard is not None and not decode_guard(user_id, finalized_at):
            self._note("decode_veto_before")
            self.reset()
            return []
        self._note("decode_calls")
        returned = False
        started_ns = time.perf_counter_ns()
        try:
            result = self._decode(pcm, self._armed is not None)
            returned = True
        finally:
            elapsed_ms = (time.perf_counter_ns() - started_ns) // 1_000_000
            with self._diag_lock:
                self._asr_diag["decode_ended"] += 1
                if not returned:
                    self._asr_diag["decode_errors"] += 1
                self._asr_diag["decode_last_ms"] = elapsed_ms
                self._asr_diag["decode_max_ms"] = max(self._asr_diag["decode_max_ms"], elapsed_ms)
        if decode_guard is not None and not decode_guard(user_id, finalized_at):
            self._note("decode_veto_after")
            self.reset()
            return []
        transcript = result.get("text", "").strip()
        words = tuple(transcript.split())
        details = result.get("result") or []
        if not words or "[unk]" in words or tuple(item.get("word") for item in details) != words:
            self._note("bad_word_metadata" if words else "empty_decode")
            return []
        confidences = [item.get("conf") for item in details]
        if any(
            not isinstance(conf, (float, int))
            or not math.isfinite(conf)
            or conf < self._confidence
            or conf > 1
            for conf in confidences
        ):
            self._note("low_or_invalid_confidence")
            return []
        # Treat predictable punctuation as syntax only. Never rewrite query words.
        normalized = tuple(word.strip(".,!?;:…").casefold() for word in words)
        # Only the complete unarmed GigaAM utterance can use the fixed skip aliases.
        # This cannot arm a command, replace a pending title or relax the .70 floor.
        if self._gigaam_whole_skip_aliases and self._armed is None and normalized in _GIGAAM_WHOLE_SKIP_ALIASES:
            if min(confidences) < .70:
                self._note("low_or_invalid_confidence")
                return []
            self._note("gigaam_whole_skip_alias")
            self.reset()
            return [(user_id, "skip", None)]
        wake_count = len(self._wake)
        has_wake = normalized[:wake_count] == self._wake
        if has_wake and len(words) == wake_count:
            self._arm(user_id, finalized_at)
            self._note("wake_armed")
            return []
        if not has_wake and self._armed is None:
            self._note("wake_mismatch")
            return []
        consumed = wake_count if has_wake else 0
        command_words = normalized[consumed:]
        if command_words in CANCEL_WORDS:
            self.reset()
            return []
        if command_words == self._skip or command_words in SKIP_ALIASES:
            self.reset()
            return [(user_id, "skip", None)]
        if command_words == ("дальше",):
            self.reset()
            return [(user_id, "playlist_next", None)]
        if command_words and command_words[0] in PLAY_VERBS:
            command_size = 1
            if command_words[0] == "поставь" and command_words[1:2] == ("трек",):
                command_size = 2
            if len(command_words) == command_size:
                self._arm(user_id, finalized_at, pending_title=True)
                self._note("title_armed")
                return []
            query = transcript.split(maxsplit=consumed + command_size)[-1]
            return self._play(user_id, query)
        # A standalone wake never makes conversation a title. This mode is only
        # armed by an explicit play verb with no title, and only for its speaker.
        if self._armed and self._armed.pending_title and not has_wake:
            # «Поставь» and «трек» can be split by a short/quiet mic gap.
            # Do not let a separated placeholder relay as a guessed title;
            # keep the original deadline instead of extending it with filler.
            if command_words == ("трек",):
                return []
            return self._play(user_id, transcript)
        self._note("no_match")
        return []

    def tick(self, *, seen_at: float | None = None, decode_guard=None) -> list[Command]:
        now = self._clock()
        if seen_at is not None:
            if not math.isfinite(seen_at) or seen_at > now:
                return []
            now = seen_at
        return self._tick(now, decode_guard)

    def _tick(self, now: float, decode_guard) -> list[Command]:
        self._expire(now)
        for user_id, (seen_at, _) in tuple(self._preroll.items()):
            if now - seen_at >= PRE_ROLL_BYTES / BYTES_PER_SECOND:
                self._preroll.pop(user_id, None)
        events: list[Command] = []
        # If both finalizations are due, the first completed stream wins.
        for user_id, utterance in sorted(
            self._utterances.items(), key=lambda item: item[1].last_loud
        ):
            if user_id in self._utterances and now - utterance.last_loud >= SILENCE_SECONDS:
                events.extend(self._finish(user_id, now, decode_guard))
        return events

    def feed(self, user_id: int, pcm: bytes, *, seen_at: float | None = None, decode_guard=None) -> list[Command]:
        # Use the local receipt stamp if the voice worker drained buffered frames.
        # This prevents ASR runtime from being treated as an artificial speech gap.
        now = self._clock()
        if seen_at is not None:
            if not math.isfinite(seen_at) or seen_at > now:
                return []
            now = seen_at
        events = self._tick(now, decode_guard)
        if self._armed and self._armed.user_id != user_id:
            return events
        if not pcm or len(pcm) % 2 or len(pcm) > MAX_FRAME_BYTES:
            return events
        loud = self.is_loud(pcm)
        utterance = self._utterances.get(user_id)
        if utterance is None:
            if not loud:
                if user_id in self._preroll or len(self._preroll) < self._max_speakers:
                    previous = self._preroll.get(user_id, (now, b""))[1]
                    self._preroll[user_id] = (now, (previous + pcm)[-PRE_ROLL_BYTES:])
                return events
            if len(self._utterances) >= self._max_speakers:
                return events
            previous = self._preroll.pop(user_id, (now, b""))[1]
            # TLS/Discord never receive this padding or real waveform; it is
            # just a short local context for the recognizer when speech starts.
            utterance = _Utterance(last_loud=now, started=now, pcm=bytearray(previous))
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
            events.extend(self._finish(user_id, now, decode_guard))
        return events

