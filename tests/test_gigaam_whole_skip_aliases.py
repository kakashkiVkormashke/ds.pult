"""Factory-level tests for a fixed set of whole GigaAM skip utterances."""

from itertools import repeat
import os
import wave
from unittest.mock import patch

import pytest

from ds_pult import __main__ as program, config, gigaam, recognizer
from ds_pult.recognizer import SpeechEngine


APPROVED_STEMS = (
    "чупеп чепеп чапеп чупец чупейп чупэп чюпеп чипеп чопеп "
    "чупип чупоп чупэпп чупепп чупейпп чупек чупет чупеб чупеф "
    "чупеш чупещ чупесп чупель чуеп чупе чуппеп"
).split()
CANONICAL = ("чупеп", "скип")
APPROVED_TEXT = (
    {f"{stem} {verb}" for stem in APPROVED_STEMS for verb in ("скип", "скийп")}
    | {f"{stem}{verb}" for stem in APPROVED_STEMS for verb in ("скип", "скийп")}
    | {"чупецкип", "чу пеп скип"}
)
ALIASES = tuple(sorted(APPROVED_TEXT - {"чупеп скип"}))
ACTOR, OTHER = 51, 52
LOUD = b"\x84\x03" * 320
SILENCE = b"\x00\x00" * 320


def response(text, confidence=.99):
    scores = repeat(confidence) if isinstance(confidence, (int, float)) else confidence
    return {"text": text, "result": [{"word": word, "conf": score} for word, score in zip(text.split(), scores)]}


class Utterances:
    def __init__(self):
        self.now = 12.
        self.reply = None
        self.decoder_armed = []

    def decode(self, _pcm, armed):
        self.decoder_armed.append(armed)
        return self.reply

    def say(self, text, *, actor=ACTOR, confidence=.99, metadata=None, guard=None):
        self.reply = response(text, confidence) if metadata is None else metadata
        out = []
        for _ in range(12):
            self.now += .02
            out += self.engine.feed(actor, LOUD, decode_guard=guard)
        self.now += .50
        out += self.engine.tick(decode_guard=guard)
        return out


@pytest.fixture
def factory_gigaam(monkeypatch, tmp_path):
    utterances = Utterances()

    def decoder(model_dir, *, cpu_threads):
        assert model_dir == tmp_path
        assert cpu_threads == 2
        return utterances.decode

    monkeypatch.setattr(gigaam, "GigaAMDecoder", decoder)
    settings = config.SpeechSettings.from_env({"ASR_MODEL_DIR": str(tmp_path)})
    utterances.engine = program._build_engine(settings, clock=lambda: utterances.now)
    return utterances


def test_exact_approved_surface_inventory_and_canonical_route():
    expected = frozenset(tuple(text.split()) for text in APPROVED_TEXT)
    assert len(APPROVED_STEMS) == len(set(APPROVED_STEMS)) == 25
    assert len(expected) == 102
    assert recognizer._GIGAAM_WHOLE_SKIP_FORMS == expected
    assert recognizer._GIGAAM_WHOLE_SKIP_ALIASES == expected - {CANONICAL}


@pytest.mark.parametrize("text", (*sorted(APPROVED_TEXT), "ЧЕПЕП, СКИЙП!", "ЧЕПЕПСКИП.", "Чупеп, скип!"))
def test_factory_accepts_each_complete_normalized_form_once(factory_gigaam, text):
    assert factory_gigaam.say(text, confidence=.70) == [(ACTOR, "skip", None)]
    expected_aliases = 0 if text in {"чупеп скип", "Чупеп, скип!"} else 1
    assert factory_gigaam.engine.diagnostic_counts().get("gigaam_whole_skip_alias", 0) == expected_aliases
    assert factory_gigaam.engine.tick() == []
    assert factory_gigaam.say("скип") == []


@pytest.mark.parametrize("text", [
    "скип", "скийп", "скипни", "чепеп", "чепепский", "чупепски",
    "чепеп ски", "чепеп скипай", "чепепскипни", "чепепскийпа", "суперчепепскип",
    "чупеп-скип", "чупеп ски-п", "чу-пепскип", "чупеп — скип", "чопепа скип",
    "чу пеп скийп", "чу пепскип", "чупецкийп", "не чупецкип", "чу пеп скип потом",
    "он сказал чепеп скип", "не чепепскип", "чепеп не скип", "чепепскийп потом", "чепеп включи трек",
    "чепеп, дальше", "чепепдальше", "чепепвруби", "чепеп с к и п", "чепепскип дальше",
    "чепепскип чепепскип", "чепеп скип чупеп скип", "чупеп скип чепеп скийп",
    "чупепскип чупепскип", "чу пеп скип чупеп скип", "чупеп скип чупеп скип",
    "чупеп скип чупеп скип", "чепеп скийп чепеп скип", "чуппеп дальше", "чупепа скип",
])
def test_no_generic_fuzzy_prefix_suffix_partial_or_duplicate(factory_gigaam, text):
    assert factory_gigaam.say(text) == []
    assert factory_gigaam.engine.diagnostic_counts().get("gigaam_whole_skip_alias", 0) == 0


@pytest.mark.parametrize("text,scores", [
    ("чепеп скип", (.699, .99)), ("чепеп скип", (.99, .699)),
    ("чепеп скийп", (.99, float("nan"))), ("чепепскип", (.699,)), ("чепепскийп", (1.01,)),
    ("чу пеп скип", (.699, .99, .99)), ("чу пеп скип", (.99, .699, .99)),
    ("чу пеп скип", (.99, .99, .699)),
])
def test_each_token_must_pass_original_confidence_gate(factory_gigaam, text, scores):
    assert factory_gigaam.say(text, confidence=scores) == []
    assert factory_gigaam.engine.diagnostic_counts()["low_or_invalid_confidence"] == 1


def test_private_opt_in_cannot_lower_alias_floor():
    fixture = Utterances()
    fixture.engine = SpeechEngine(
        ".", wake_phrase="чупеп", min_confidence=.60, decoder=fixture.decode,
        _clock=lambda: fixture.now, _gigaam_whole_skip_aliases=True,
    )
    assert fixture.say("чепепскип", confidence=.65) == []
    assert fixture.engine.diagnostic_counts()["low_or_invalid_confidence"] == 1


@pytest.mark.parametrize("metadata", [
    {"text": "чепепскип"},
    {"text": "чепепскип", "result": [{"word": "скип", "conf": .99}]},
])
def test_no_bypass_for_missing_or_misaligned_word_metadata(factory_gigaam, metadata):
    assert factory_gigaam.say("", metadata=metadata) == []
    assert factory_gigaam.engine.diagnostic_counts()["bad_word_metadata"] == 1


@pytest.mark.parametrize("veto", ["before", "after"])
def test_decode_guards_still_prevent_alias_dispatch(factory_gigaam, veto):
    calls = []

    def guard(actor, _stamp):
        assert actor == ACTOR
        calls.append(True)
        return veto == "after" and len(calls) == 1

    assert factory_gigaam.say("чепепскип", guard=guard) == []
    assert factory_gigaam.engine.diagnostic_counts()[f"decode_veto_{veto}"] == 1
    assert len(factory_gigaam.decoder_armed) == (veto == "after")


def test_standalone_alias_never_arms_and_only_original_armed_actor_can_skip(factory_gigaam):
    g = factory_gigaam
    assert g.say("чепеп") == []
    assert g.say("скип") == []
    assert g.say("чупеп") == []
    assert g.say("чепепскийп", actor=OTHER) == []
    assert g.say("скип", actor=OTHER) == []
    assert g.say("чепеп скип") == []  # Aliases do not replace the armed grammar.
    assert g.say("скип") == [(ACTOR, "skip", None)]
    assert g.engine.diagnostic_counts()["wake_armed"] == 1
    assert g.engine.diagnostic_counts().get("gigaam_whole_skip_alias", 0) == 0


@pytest.mark.parametrize("stem", [stem for stem in APPROVED_STEMS if stem != "чупеп"])
def test_noncanonical_stems_never_arm_a_separate_command(factory_gigaam, stem):
    assert factory_gigaam.say(stem) == []
    assert factory_gigaam.say("скип") == []
    assert factory_gigaam.engine.diagnostic_counts().get("wake_armed", 0) == 0


@pytest.mark.parametrize("text", ALIASES)
def test_pending_title_owned_by_caller_is_not_stolen(factory_gigaam, text):
    assert factory_gigaam.say("чупеп включи") == []
    assert factory_gigaam.say(text, actor=OTHER) == []
    if text == "чупеп скийп":
        # The genuine wake prefix keeps the original unrecognized-command
        # behavior and leaves the pending title available for the same speaker.
        assert factory_gigaam.say(text) == []
        assert factory_gigaam.say("Пример названия") == [(ACTOR, "play", "Пример названия")]
    else:
        assert factory_gigaam.say(text) == [(ACTOR, "play", text)]
    assert factory_gigaam.engine.diagnostic_counts().get("gigaam_whole_skip_alias", 0) == 0


def test_canonical_commands_keep_original_dispatch_and_exact_title(factory_gigaam):
    g = factory_gigaam
    assert g.say("Чупеп, скип!") == [(ACTOR, "skip", None)]
    assert g.say("чупеп скипни") == [(ACTOR, "skip", None)]
    assert g.say("чупеп дальше") == [(ACTOR, "playlist_next", None)]
    assert g.say("Чупеп, включи Пример  названия!") == [(ACTOR, "play", "Пример  названия!")]
    assert g.engine.diagnostic_counts().get("gigaam_whole_skip_alias", 0) == 0


@pytest.mark.parametrize("backend", ["generic", "vosk"])
def test_not_enabled_on_generic_constructor_or_vosk_factory(backend, monkeypatch):
    legacy = Utterances()
    clock = lambda: legacy.now
    if backend == "generic":
        legacy.engine = SpeechEngine(".", wake_phrase="чупеп", decoder=legacy.decode, _clock=clock)
        canonical = "чупеп скип"
    else:
        monkeypatch.setattr(SpeechEngine, "_vosk_decoder", lambda _self, _model: legacy.decode)
        legacy.engine = program._build_engine(config.SpeechSettings.from_env({"ASR_BACKEND": "vosk"}), clock=clock)
        canonical = "музон слушай скип"
    for text in ALIASES:
        assert legacy.say(text) == []
    assert legacy.say(canonical) == [(ACTOR, "skip", None)]


def test_unmodified_offline_cli_uses_gigaam_factory_alias(tmp_path, monkeypatch, capsys):
    for name in gigaam.MODEL_FILES:
        (tmp_path / name).touch()
    sample = tmp_path / "synthetic.wav"
    with wave.open(str(sample), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        file.writeframes(LOUD * 12 + SILENCE * 30)
    monkeypatch.setattr(gigaam, "GigaAMDecoder", lambda *_a, **_kw: lambda *_: response("чепепскийп", .748))
    with patch.dict(os.environ, {"ASR_MODEL_DIR": str(tmp_path), "DRY_RUN": "true"}, clear=True):
        assert program.main(["--probe-wav", str(sample)]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == "skip\n"


@pytest.mark.parametrize("phrase,scores", [("чепеп скийп", (.748, .80)), ("чу пеп скип", (.80, .81, .82))])
@pytest.mark.parametrize("scenario", ["consented", "no_role", "role_revoked_while_decoding"])
def test_factory_alias_routes_only_through_current_consent_and_real_preview(
    scenario, phrase, scores, tmp_path, monkeypatch, capsys,
):
    import asyncio
    import logging
    import struct
    from threading import Event
    from types import SimpleNamespace as S

    discord = pytest.importorskip("discord")
    from test_relay_entrypoint import (
        GUILD, HUMAN, MUZON, ROLE, SDK_LOGGERS, TOKEN, VoiceRoom, block_network, fixture_env,
    )

    network_attempts = block_network(monkeypatch)
    entered, release = Event(), Event()
    if scenario != "role_revoked_while_decoding":
        release.set()
    captured = []
    sends = []

    def synthetic_decode(_pcm, _armed):
        entered.set()
        if not release.wait(2):
            raise AssertionError("Synthetic gate barrier timed out")
        return response(phrase, scores)

    async def until(predicate):
        async with asyncio.timeout(3):
            while not predicate():
                await asyncio.sleep(.01)

    async def simulate(client):
        assert client.config.dry_run and not client._send_enabled
        role = S(id=ROLE, name="Чупеп", managed=False)
        bot = S(id=client.config.bot_id, bot=True, roles=[])
        muzon = S(id=MUZON, bot=True, roles=[])
        human = S(id=HUMAN, bot=False, roles=[] if scenario == "no_role" else [role])
        members = {member.id: member for member in (bot, muzon, human)}

        async def fetch(user_id):
            return members[user_id]

        async def forbidden_send(*_args, **_kwargs):
            sends.append(True)
            raise AssertionError("Preview attempted a Discord send")

        guild = S(id=GUILD, unavailable=False, me=bot, roles=[role], voice_client=None,
                  get_member=members.get, fetch_member=fetch)
        human.guild = guild
        room = VoiceRoom(client, guild, members.values())
        guild.voice_channels = [room]
        guild.get_channel = lambda _id: S(send=forbidden_send)
        client._connection.user = bot
        client._connection._add_guild(guild)
        try:
            client._connection.call_handlers("ready")
            client.dispatch("ready")
            await until(lambda: guild.voice_client is not None)
            if scenario == "no_role":
                assert guild.voice_client.sink is None
                assert not entered.is_set() and not client.allowed_user_ids
            else:
                await until(lambda: guild.voice_client.sink is not None)
                sink = guild.voice_client.sink
                packet = S(pcm=struct.pack("<h", 1700) * 1920)
                for _ in range(10):
                    await asyncio.to_thread(sink.write, packet, human)
                    await asyncio.sleep(.02)
                await until(entered.is_set)
                if scenario == "role_revoked_while_decoding":
                    before = S(id=HUMAN, guild=guild, roles=[role])
                    human.roles = []
                    await client.on_member_update(before, human)
                    assert not client.allowed_user_ids
                    release.set()
                    await until(lambda: client.engine.diagnostic_counts().get("decode_veto_after", 0) == 1)
                else:
                    await until(lambda: client._pipeline_diag["relay_preview"] == 1)
            captured.append((client._pipeline_diag["relay_preview"],
                             client.engine.diagnostic_counts().get("gigaam_whole_skip_alias", 0)))
            assert client._relay_queue.empty()
        finally:
            release.set()
            await client.close()

    def fake_run(client, token):
        assert token == TOKEN
        client.loop.run_until_complete(simulate(client))

    monkeypatch.setattr(gigaam, "GigaAMDecoder", lambda *_a, **_kw: synthetic_decode)
    monkeypatch.setattr(discord, "VoiceChannel", VoiceRoom)
    monkeypatch.setattr(discord.Client, "run", fake_run)
    loggers = [(logger, logger.level, logger.propagate, logger.handlers[:])
               for logger in map(logging.getLogger, SDK_LOGGERS)]
    try:
        with patch.dict(os.environ, fixture_env(tmp_path, live=False), clear=True), asyncio.Runner() as runner:
            runner.get_loop()
            assert program.main([]) == 0
    finally:
        for logger, level, propagate, handlers in loggers:
            logger.setLevel(level)
            logger.propagate = propagate
            logger.handlers[:] = handlers
    assert captured == ([(1, 1)] if scenario == "consented" else [(0, 0)])
    assert sends == [] and network_attempts == []
    console = capsys.readouterr()
    assert phrase not in console.out + console.err
