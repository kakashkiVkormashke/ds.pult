"""Offline cross-component checks; no Discord session or microphone is used."""

import struct
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

try:
    import discord
except ImportError:
    discord = None

from ds_pult.protocol import ProtocolError, ReplayGuard, decode_relay, decode_skip, encode_play, encode_skip
from ds_pult.recognizer import SpeechEngine


class SpeechRelayTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.results = {}
        self.decode_calls = []
        self.engine = SpeechEngine(
            "unused", wake_phrase="музон слушай", _clock=lambda: self.now, _decode=self.decode
        )

    def decode(self, pcm, armed):
        marker = struct.unpack_from("<h", pcm)[0]
        self.decode_calls.append((marker, armed))
        phrase, confidence = self.results[marker]
        return {
            "text": phrase,
            "result": [{"word": word, "conf": confidence} for word in phrase.split()],
        }

    def speech(self, user_id, marker, phrase, confidence=0.99):
        self.results[marker] = phrase, confidence
        return self.engine.feed(user_id, struct.pack("<h", marker) * 2100)

    def finish(self, advance=0.49):
        self.now += advance
        return self.engine.tick()

    def test_same_utterance_attributes_relay_to_human_and_rejects_replay(self):
        self.assertEqual(self.speech(42, 900, "музон слушай скип"), [])
        [(user_id, command, query)] = self.finish()
        self.assertIsNone(query)
        self.assertEqual(command, "skip")
        content, footer = encode_skip(guild_id=13, voice_channel_id=12, user_id=user_id, now=self.now)
        self.assertEqual(content, "скип")
        envelope = decode_skip(content, footer, now=self.now)
        self.assertEqual((envelope.guild_id, envelope.voice_channel_id, envelope.user_id), (13, 12, 42))
        replay_guard = ReplayGuard()
        self.assertTrue(replay_guard.claim(envelope, now=self.now))
        self.assertFalse(replay_guard.claim(envelope, now=self.now))
        with self.assertRaises(ProtocolError):
            decode_skip(content, footer, now=self.now + 21)
        self.assertEqual(self.finish(), [])

    def test_only_caller_is_decoded_until_response_or_expiry(self):
        self.speech(42, 900, "музон слушай")
        self.now += 0.1
        self.speech(43, 901, "музон слушай скип")
        self.assertEqual(self.finish(), [])
        self.assertEqual(self.decode_calls, [(900, False)])
        self.assertEqual(self.speech(43, 901, "музон слушай скип"), [])
        self.assertEqual(self.finish(), [])
        self.speech(42, 902, "скип")
        self.assertEqual(self.finish(), [(42, "skip", None)])
        self.assertEqual(self.decode_calls, [(900, False), (902, True)])

    def test_rejects_no_wake_low_confidence_unknown_and_expired_window(self):
        for phrase, confidence in (
            ("скип", 0.99),
            ("музон слушай скип", 0.65),
            ("музон слушай [unk] скип", 0.99),
        ):
            with self.subTest(phrase=phrase, confidence=confidence):
                self.speech(42, 900, phrase, confidence)
                self.assertEqual(self.finish(), [])
        self.speech(42, 900, "музон слушай")
        self.assertEqual(self.finish(), [])
        self.assertEqual(self.finish(4.01), [])
        self.speech(42, 900, "скип")
        self.assertEqual(self.finish(), [])

    def test_arbitrary_title_survives_speech_and_relay_only_for_caller(self):
        title = "ядерный унитаз говно пизда"
        self.speech(42, 900, "музон слушай")
        self.assertEqual(self.finish(), [])
        self.speech(43, 901, "включи " + title)
        self.assertEqual(self.finish(), [])
        self.speech(42, 902, "не включай " + title)
        self.assertEqual(self.finish(), [])
        self.speech(42, 903, "вруби " + title)
        [(actual_user, actual_command, query)] = self.finish()
        self.assertEqual((actual_user, actual_command, query), (42, "play", title))
        content, footer = encode_play(
            guild_id=13, voice_channel_id=12, user_id=actual_user,
            query=query, now=self.now
        )
        self.assertEqual(content, title)
        self.assertNotIn(title, footer)
        relay = decode_relay(content, footer, now=self.now)
        self.assertEqual((relay.command, relay.user_id, relay.query), ("play", 42, title))

    def test_same_utterance_play_requires_a_nonempty_title(self):
        self.speech(42, 900, "музон слушай включи")
        self.assertEqual(self.finish(), [])
        self.speech(42, 900, "музон слушай включи сырой звук")
        self.assertEqual(self.finish(), [(42, "play", "сырой звук")])

    def test_reset_drops_armed_state_and_pending_frame(self):
        self.speech(42, 900, "музон слушай")
        self.assertEqual(self.finish(), [])
        self.speech(42, 900, "скип")
        self.engine.reset()
        self.assertEqual(self.finish(), [])
        self.speech(42, 900, "скип")
        self.assertEqual(self.finish(), [])



class FakeVoiceTransport:
    def __init__(self, room):
        self.channel = room
        self.sink = None

    def is_connected(self):
        return True

    def is_dave_connection(self):
        return True

    def is_recording(self):
        return self.sink is not None

    def start_recording(self, sink):
        self.sink = sink

    def stop_recording(self):
        self.sink = None

    async def disconnect(self, *, force):
        assert force
        self.stop_recording()
        self.channel.guild.voice_client = None


class FakeVoiceChannel:
    def __init__(self, snowflake, guild, members):
        self.id = snowflake
        self.guild = guild
        self.members = members
        self.connect_calls = []

    async def connect(self, **kwargs):
        self.connect_calls.append(kwargs)
        self.guild.voice_client = FakeVoiceTransport(self)
        return self.guild.voice_client


class FakeTextChannel:
    def __init__(self, guild):
        self.guild = guild
        self.send = AsyncMock()
        self.permissions = SimpleNamespace(view_channel=True, send_messages=True, embed_links=True)

    def permissions_for(self, member):
        return self.permissions


@unittest.skipIf(discord is None, "Install the project's pinned Pycord to test its Discord adapter")
class DiscordVoiceRelayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from ds_pult import discord_bot
        from ds_pult.config import Config

        config = Config.from_env({
            "DISCORD_TOKEN": "fixture",
            "PULT_BOT_ID": "51",
            "MUZON_BOT_ID": "52",
            "IGNORE_BOT_IDS": "53",
            "DISCORD_GUILD_ID": "54",
            "REQUEST_CHANNEL_ID": "55",
            "ALLOWED_VOICE_CHANNEL_IDS": "56,57",
            "OPTED_IN_USER_IDS": "42,43",
        })
        self.config = config
        self.remote = discord_bot.make_client(config, None)
        self.addAsyncCleanup(self.remote.close)
        substitutions = (
            patch.object(discord, "VoiceChannel", FakeVoiceChannel),
            patch.object(discord, "TextChannel", FakeTextChannel),
        )
        for substitution in substitutions:
            substitution.start()
            self.addCleanup(substitution.stop)
        self.user = SimpleNamespace(id=42, bot=False)
        self.other = SimpleNamespace(id=43, bot=False)
        self.muzon = SimpleNamespace(id=52, bot=True, voice=None)
        self.bot = SimpleNamespace(id=53, bot=True)
        self.guest = SimpleNamespace(id=44, bot=False)
        self.guild = SimpleNamespace(
            id=54, unavailable=False, voice_client=None, get_member=lambda _: self.muzon,
            me=SimpleNamespace(voice=SimpleNamespace(deaf=False, self_deaf=False)),
        )
        self.room = FakeVoiceChannel(56, self.guild, [self.user, self.other, self.muzon, self.bot])
        self.second = FakeVoiceChannel(57, self.guild, list(self.room.members))
        self.text = FakeTextChannel(self.guild)
        self.remote.is_ready = lambda: True
        self.remote.get_guild = lambda snowflake: self.guild if snowflake == 54 else None
        self.remote.get_channel = lambda snowflake: self.text if snowflake == 55 else None

    async def test_follow_and_discard_bot_unknown_and_stale_frames(self):
        self.muzon.voice = SimpleNamespace(channel=self.room)
        await self.remote._reconcile()
        sink = self.guild.voice_client.sink
        self.assertIsNotNone(sink)
        from ds_pult.discord_bot import _MutedVoiceClient
        voice_cls = self.room.connect_calls[0]["cls"]
        self.assertIs(voice_cls, _MutedVoiceClient)
        muted_voice_client = object.__new__(voice_cls)
        muted_voice_client._connection = SimpleNamespace(connect=AsyncMock())
        await muted_voice_client.connect(reconnect=True, timeout=12.0)
        muted_voice_client._connection.connect.assert_awaited_once_with(
            reconnect=True, timeout=12.0, self_deaf=False, self_mute=True, resume=False
        )
        chunk = SimpleNamespace(pcm=bytes(3840))
        for source in (self.muzon, self.bot, self.guest, None):
            sink.write(chunk, source)
        self.assertTrue(self.remote._frames.empty())
        sink.write(chunk, self.user)
        self.assertEqual(self.remote._frames.get_nowait()[1], self.user.id)

        before = sink.generation
        self.muzon.voice.channel = self.second
        await self.remote._reconcile()
        self.assertIs(self.guild.voice_client.channel, self.second)
        self.assertNotEqual(before, self.remote.generation)
        sink.write(chunk, self.user)
        self.assertTrue(self.remote._frames.empty())

        self.second.members.append(self.guest)
        await self.remote._reconcile()
        self.assertIsNone(self.guild.voice_client.sink)
        self.assertFalse(self.remote.allowed_user_ids)

        self.second.members.remove(self.guest)
        self.guild.voice_client.is_dave_connection = lambda: False
        await self.remote._reconcile()
        self.assertIsNone(self.guild.voice_client.sink)
        self.assertFalse(self.remote.allowed_user_ids)

        self.muzon.voice = None
        await self.remote._reconcile()
        self.assertIsNone(self.guild.voice_client)

    async def test_default_dry_run_never_sends_and_requires_current_human(self):
        self.muzon.voice = SimpleNamespace(channel=self.room)
        await self.remote._reconcile()
        await self.remote._relay(self.user.id, "skip", self.remote.generation)
        self.text.send.assert_not_awaited()

        from dataclasses import replace
        self.remote.config = replace(self.config, dry_run=False)
        before = self.remote.generation
        await self.remote._relay(self.guest.id, "skip", before)
        await self.remote._relay(self.user.id, "skip", before - 1)
        self.text.send.assert_not_awaited()

        await self.remote._relay(self.user.id, "skip", before)
        self.text.send.assert_awaited_once()
        (content,), kwargs = self.text.send.await_args
        self.assertEqual(content, "скип")
        footer = kwargs["embed"].footer.text
        self.assertEqual(decode_skip(content, footer).user_id, self.user.id)
        self.assertFalse(kwargs["allowed_mentions"].everyone)

    async def test_play_message_contains_only_original_title_and_separate_footer(self):
        from dataclasses import replace
        self.remote.config = replace(self.config, dry_run=False)
        self.muzon.voice = SimpleNamespace(channel=self.room)
        await self.remote._reconcile()
        title = "это да это нет"
        await self.remote._relay(self.user.id, "play", self.remote.generation, title)
        self.text.send.assert_awaited_once()
        (content,), kwargs = self.text.send.await_args
        self.assertEqual(content, title)
        self.assertFalse(kwargs["allowed_mentions"].everyone)
        footer = kwargs["embed"].footer.text
        self.assertNotIn(title, footer)
        relay = decode_relay(content, footer)
        self.assertEqual((relay.command, relay.user_id, relay.query), ("play", self.user.id, title))

        self.text.send.reset_mock()
        await self.remote._relay(self.user.id, "play", self.remote.generation, "скип")
        (content,), kwargs = self.text.send.await_args
        self.assertEqual(content, "скип")
        self.assertEqual(decode_relay(content, kwargs["embed"].footer.text).command, "play")

    async def test_playlist_control_distinct_from_skip_and_embeds_required(self):
        from dataclasses import replace
        self.remote.config = replace(self.config, dry_run=False)
        self.muzon.voice = SimpleNamespace(channel=self.room)
        await self.remote._reconcile()
        self.text.permissions.embed_links = False
        await self.remote._relay(self.user.id, "playlist_next", self.remote.generation)
        self.text.send.assert_not_awaited()

        self.text.permissions.embed_links = True
        await self.remote._relay(self.user.id, "playlist_next", self.remote.generation)
        self.text.send.assert_awaited_once()
        (content,), kwargs = self.text.send.await_args
        self.assertEqual(content, "дальше")
        relay = decode_relay(content, kwargs["embed"].footer.text)
        self.assertEqual((relay.command, relay.user_id, relay.query),
                         ("playlist_next", self.user.id, None))


if __name__ == "__main__":
    unittest.main()
