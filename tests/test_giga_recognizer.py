from collections import deque
import math
import unittest

from ds_pult.gigaam import _word_details
from ds_pult.recognizer import PRE_ROLL_BYTES, POST_ROLL_BYTES, SpeechEngine


LOUD = b"\xf4\x01" * 320
SILENCE = b"\0\0" * 320


def result(text, confidence=0.99):
    return {"text": text, "result": [{"word": w, "conf": confidence} for w in text.split()]}


class GigaSpeechTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.responses = deque()
        self.calls = []
        self.engine = SpeechEngine(".", decoder=self.decode, wake_phrase="чупеп", _clock=lambda: self.now)

    def decode(self, pcm, armed):
        self.calls.append((len(pcm), armed))
        return self.responses.popleft()

    def utterance(self, text, *, uid=10, conf=.99):
        self.responses.append(result(text, conf))
        self.frames(uid, LOUD, 12)
        self.now += .50
        return self.engine.tick()

    def frames(self, uid, frame, n):
        for _ in range(n):
            self.now += .02
            self.assertEqual(self.engine.feed(uid, frame), [])

    def test_generic_engine_keeps_exact_name_and_command_prefix(self):
        for text in ("чепеп скип", "чуппеп дальше", "он сказал чупеп дальше", "чупеп не скипай", "чупепа скип"):
            self.assertEqual(self.utterance(text), [])
        self.assertEqual(self.utterance("Чупеп, дальше!"), [(10, "playlist_next", None)])

    def test_deferred_title_is_for_same_speaker(self):
        self.assertEqual(self.utterance("чупеп поставь трек"), [])
        self.frames(20, LOUD, 12)
        self.now += .50
        self.assertEqual(self.engine.tick(), [])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.utterance("Грязные панталоны бабушки!"), [(10, "play", "Грязные панталоны бабушки!")])
        self.assertEqual(self.calls[-1][1], True)

    def test_title_not_after_wake_without_play_verb(self):
        self.assertEqual(self.utterance("чупеп"), [])
        self.assertEqual(self.utterance("это да это нет"), [])
        self.assertEqual(self.utterance("включи это да  это нет"), [(10, "play", "это да  это нет")])

    def test_deferred_title_requires_exact_verb_and_is_not_always_armed(self):
        self.assertEqual(self.utterance("чупеп не поставь трек"), [])
        self.assertEqual(self.utterance("ради теста"), [])
        self.assertEqual(self.utterance("чупеп поставь трек"), [])
        self.now += 4.1
        self.engine.tick()
        self.assertEqual(self.utterance("это да это нет"), [])

    def test_deferred_title_control_and_cancellation(self):
        self.assertEqual(self.utterance("чупеп поставь трек"), [])
        self.assertEqual(self.utterance("нет"), [])
        self.assertEqual(self.utterance("это да это нет"), [])
        self.assertEqual(self.utterance("чупеп включи"), [])
        self.assertEqual(self.utterance("дальше"), [(10, "playlist_next", None)])

    def test_same_utterance_keeps_exact_payload_and_raw_punctuation(self):
        self.assertEqual(
            self.utterance("Чупеп, поставь трек Жопа, ГОВНО  унитаз."),
            [(10, "play", "Жопа, ГОВНО  унитаз.")],
        )

    def test_split_track_marker_does_not_become_a_title(self):
        self.assertEqual(self.utterance("чупеп поставь"), [])
        self.assertEqual(self.utterance("трек"), [])
        self.assertEqual(self.utterance("это да это нет"), [(10, "play", "это да это нет")])

    def test_split_track_marker_does_not_extend_original_deadline(self):
        self.assertEqual(self.utterance("чупеп поставь"), [])
        self.now += 2
        self.assertEqual(self.utterance("трек"), [])
        self.now += 2
        self.assertEqual(self.utterance("это да это нет"), [])

    def test_unreliable_deferred_title_does_not_send(self):
        self.assertEqual(self.utterance("чупеп поставь трек"), [])
        self.assertEqual(self.utterance("сомнительный трек", conf=.5), [])

    def test_bounded_context_when_discord_sends_no_tail_packets(self):
        self.frames(10, SILENCE, 20)
        self.assertEqual(self.utterance("чупеп скип"), [(10, "skip", None)])
        self.assertEqual(self.calls[-1][0], PRE_ROLL_BYTES + 12 * len(LOUD) + POST_ROLL_BYTES)

    def test_discard_preroll_on_reset(self):
        self.frames(10, SILENCE, 20)
        self.engine.reset(10)
        self.assertEqual(self.utterance("чупеп скип"), [(10, "skip", None)])
        self.assertEqual(self.calls[-1][0], 12 * len(LOUD) + POST_ROLL_BYTES)

    def test_receive_timestamps_do_not_merge_two_queued_phrases(self):
        self.responses.extend([result("чупеп"), result("скип")])
        self.now = 2.0
        events = []
        for start in (0.0,.8):
            for i in range(12):
                events.extend(self.engine.feed(10, LOUD, seen_at=start+.02*i))
        events += self.engine.tick()
        self.assertEqual(events, [(10,"skip",None)])
        self.assertEqual([armed for _,armed in self.calls], [False, True])


class GigaWordDetailsTest(unittest.TestCase):
    def test_groups_character_scores_without_guessing_text(self):
        text = "Да  нет"
        scores = [math.log(prob) for prob in [.81,1,.25,.25,1,1,1]]
        details = _word_details(text, list(text), scores)
        self.assertEqual([detail["word"] for detail in details], ["Да", "нет"])
        self.assertAlmostEqual(details[0]["conf"], .9)
        self.assertEqual(details[1]["conf"], 1)

    def test_empty_invalid_probability_or_alignment_fail_closed(self):
        self.assertEqual(_word_details("но", ["д","а"], [0,0]), [])
        self.assertEqual(_word_details("да", ["д","а"], [float("nan"),0]), [])
        self.assertEqual(_word_details("да", ["д","а"], [.001,0]), [])
        self.assertEqual(_word_details("да", ["д","а"], [0]), [])

