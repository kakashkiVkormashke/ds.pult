from collections import deque
import unittest

from ds_pult.recognizer import SpeechEngine


LOUD = b"\xf4\x01" * 320
SILENCE = b"\0\0" * 320


def result(text, confidence=0.99):
    return {"text": text, "result": [{"word": w, "conf": confidence} for w in text.split()]}


class SpeechEngineTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.responses = deque()
        self.calls = []
        self.engine = SpeechEngine(
            "unused", _clock=lambda: self.now, _decode=self.decode
        )

    def decode(self, pcm, armed):
        self.calls.append((len(pcm), armed))
        return self.responses.popleft()

    def speak(self, user_id, waveform=LOUD, frames=12):
        events = []
        for _ in range(frames):
            self.now += .02
            events.extend(self.engine.feed(user_id, waveform))
        return events

    def stop(self, seconds=.5):
        self.now += seconds
        return self.engine.tick()

    def test_same_utterance_and_no_repeat(self):
        self.responses.append(result("музон слушай скип"))
        self.assertEqual(self.speak(10), [])
        self.assertEqual(self.stop(), [(10, "skip", None)])
        self.assertEqual(self.stop(), [])

    def test_only_caller_can_complete_armed_request(self):
        self.responses.extend([result("музон слушай"), result("скип")])
        self.speak(10)
        self.assertEqual(self.stop(), [])
        self.speak(20)
        self.assertEqual(self.stop(), [])
        self.assertEqual(len(self.calls), 1)
        self.speak(10)
        self.assertEqual(self.stop(), [(10, "skip", None)])
        self.assertEqual([armed for _, armed in self.calls], [False, True])

    def test_expired_request_and_skip_without_wake(self):
        self.responses.extend([result("музон слушай"), result("скип")])
        self.speak(10)
        self.stop()
        self.assertEqual(self.stop(4), [])
        self.speak(10)
        self.assertEqual(self.stop(), [])
        self.assertEqual([armed for _, armed in self.calls], [False, False])

    def test_rejects_unknown_extra_low_confidence_and_missing_details(self):
        for response in (
            result("музон слушай скип [unk]"),
            result("музон слушай скип", .40),
            result("музон слушай скип", float("nan")),
            {"text": "музон слушай скип"},
        ):
            self.responses.append(response)
            self.speak(10)
            self.assertEqual(self.stop(), [])

    def test_continuous_silence_packets_flush_utterance(self):
        self.responses.append(result("музон слушай скип"))
        self.speak(10)
        self.assertEqual(self.speak(10, SILENCE, 24), [(10, "skip", None)])

    def test_no_decoding_silence_and_long_audio(self):
        self.speak(10, SILENCE)
        self.assertEqual(self.stop(), [])
        self.speak(10, LOUD, 301)
        self.assertEqual(self.stop(), [])
        self.assertFalse(self.calls)

    def test_reset_discards_audio_and_armed_state(self):
        self.speak(10)
        self.engine.reset(10)
        self.assertEqual(self.stop(), [])
        self.responses.extend([result("музон слушай"), result("скип")])
        self.speak(10)
        self.stop()
        self.engine.reset()
        self.speak(10)
        self.assertEqual(self.stop(), [])
        self.assertEqual([armed for _, armed in self.calls], [False, False])

    def test_title_text_kept_and_negation_rejected(self):
        self.responses.extend([
            result("музон слушай не скипай трек"),
            result("музон слушай включи ядерный унитаз говно пизда"),
            result("музон слушай"),
            result("вруби ядерный унитаз"),
        ])
        self.speak(10)
        self.assertEqual(self.stop(), [])
        self.speak(10)
        self.assertEqual(self.stop(), [(10, "play", "ядерный унитаз говно пизда")])
        self.speak(10)
        self.assertEqual(self.stop(), [])
        self.speak(10)
        self.assertEqual(self.stop(), [(10, "play", "ядерный унитаз")])

    def test_deadline_limits_start_but_not_end_of_command(self):
        self.responses.extend([result("музон слушай"), result("включи ядерный унитаз")])
        self.speak(10)
        self.stop()
        self.now += 3.8  # first packet inside the four-second start window
        self.assertEqual(self.speak(10, LOUD, 70), [])
        self.assertEqual(self.stop(), [(10, "play", "ядерный унитаз")])

    def test_explicit_skip_aliases_do_not_enable_fuzzy_matches(self):
        for phrase in ("скипни", "поменяй трек"):
            self.responses.append(result("музон слушай " + phrase))
            self.speak(10)
            self.assertEqual(self.stop(), [(10, "skip", None)])
        self.responses.append(result("музон слушай не меняй трек"))
        self.speak(10)
        self.assertEqual(self.stop(), [])



    def test_playlist_next_requires_wake_and_is_not_skip(self):
        for phrase, expected in (
            ("дальше", []),
            ("музон слушай не дальше", []),
            ("музон слушай дальше", [(10, "playlist_next", None)]),
            ("музон слушай", []),
            ("дальше", [(10, "playlist_next", None)]),
        ):
            self.responses.append(result(phrase))
            self.speak(10)
            self.assertEqual(self.stop(), expected)
