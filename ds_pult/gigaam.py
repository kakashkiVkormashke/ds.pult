"""Offline GigaAM v3 character CTC; no remote transcription or audio retention."""

from __future__ import annotations

import math
from pathlib import Path

from .recognizer import MAX_UTTERANCE_BYTES, POST_ROLL_BYTES, SAMPLE_RATE

MODEL_FILES = ("config.json", "v3_vocab.txt", "v3_ctc.int8.onnx")


def _word_details(text: str, tokens: list[str], logprobs: list[float]) -> list[dict]:
    # The character model exposes one score per emitted token (including blanks
    # already removed by CTC). Its token list forms the unformatted transcript.
    # Per-word geometric mean is a heuristic, not calibrated ASR confidence.
    if len(tokens) != len(logprobs) or "".join(tokens).strip() != text:
        return []
    words = []
    word_chars = []
    word_scores = []
    for token, score in zip(tokens, logprobs, strict=True):
        if not token or not math.isfinite(score) or score > 0:
            return []
        for char in token:
            if char.isspace():
                if word_chars:
                    words.append(dict(word="".join(word_chars), conf=math.exp(sum(word_scores) / len(word_scores))))
                    word_chars.clear()
                    word_scores.clear()
            else:
                word_chars.append(char)
                word_scores.append(score)
    if word_chars:
        words.append(dict(word="".join(word_chars), conf=math.exp(sum(word_scores) / len(word_scores))))
    return words


class GigaAMDecoder:
    """Callable decoder for SpeechEngine, accepts mono 16 kHz signed 16-bit PCM."""

    def __init__(self, model_path: str | Path, *, cpu_threads: int = 2):
        import numpy as np
        import onnx_asr
        import onnxruntime as rt

        if not 1 <= cpu_threads <= 4:
            raise ValueError("GigaAM CPU threads must be between 1 and 4")
        path = Path(model_path).resolve()
        missing = [name for name in MODEL_FILES if not (path / name).is_file()]
        if missing:
            raise ValueError("missing local GigaAM files: " + ", ".join(missing))
        self._np = np
        options = rt.SessionOptions()
        options.intra_op_num_threads = cpu_threads
        options.inter_op_num_threads = 1
        self._model = onnx_asr.load_model(
            "gigaam-v3-ctc",
            path=path,
            quantization="int8",
            sess_options=options,
            providers=["CPUExecutionProvider"],
        ).with_timestamps()

    def __call__(self, pcm: bytes, _armed: bool) -> dict:
        if not pcm or len(pcm) % 2 or len(pcm) > MAX_UTTERANCE_BYTES + POST_ROLL_BYTES:
            return {"text": "", "result": []}
        waveform = self._np.frombuffer(pcm, dtype="<i2").astype(self._np.float32) / 32768
        result = self._model.recognize(waveform, sample_rate=SAMPLE_RATE)
        text = result.text.strip()
        tokens, logprobs = result.tokens, result.logprobs
        details = [] if tokens is None or logprobs is None else _word_details(text, tokens, logprobs)
        return {"text": text, "result": details}

