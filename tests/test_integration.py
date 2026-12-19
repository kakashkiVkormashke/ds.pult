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

    def test_separate_play_command_marker_is_not_a_title(self):
        # Real speech can have pauses between the verb, the command marker,
        # and a title. These are synthetic decoder words, not stored audio.
        self.speech(42, 900, "музон слушай поставь")
        self.assertEqual(self.finish(), [])
        self.speech(42, 901, "трек")
        self.assertEqual(self.finish(), [])
        self.speech(43, 902, "посторонний разговор")
        self.assertEqual(self.finish(), [])
        self.speech(42, 903, "нейтральное название")
        [(uid, command, title)] = self.finish()
        self.assertEqual((uid, command, title), (42, "play", "нейтральное название"))
        content, footer = encode_play(guild_id=13, voice_channel_id=12, user_id=uid,
                                      query=title, now=self.now)
        self.assertEqual(content, title)
        self.assertEqual(decode_relay(content, footer, now=self.now).user_id, 42)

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
        self.voice_only = {}

    @property
    def voice_states(self):
        roster = {
            member.id: SimpleNamespace(channel=self, deaf=False, self_deaf=False)
            for member in self.members
            if member.id != self.guild.muzon.id
            or getattr(self.guild.muzon.voice, "channel", None) is self
        }
        roster.update(self.voice_only)
        transport = self.guild.voice_client
        if transport is not None and transport.channel is self:
            roster[51] = SimpleNamespace(channel=self, deaf=False, self_deaf=False)
        return roster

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
        self.cached = {
            member.id: member for member in (self.user, self.other, self.muzon, self.bot, self.guest)
        }
        self.guild = SimpleNamespace(
            id=54, unavailable=False, voice_client=None, get_member=self.cached.get,
            me=SimpleNamespace(id=51, bot=True, voice=SimpleNamespace(deaf=False, self_deaf=False)),
            muzon=self.muzon,
        )
        self.cached[51] = self.guild.me
        self.guild.fetch_member = AsyncMock(side_effect=lambda uid: self.cached.get(uid))
        self.room = FakeVoiceChannel(56, self.guild, [self.user, self.other, self.muzon, self.bot])
        self.second = FakeVoiceChannel(57, self.guild, list(self.room.members))
        self.guild.voice_channels = [self.room, self.second]
        self.text = FakeTextChannel(self.guild)
        self.remote.is_ready = lambda: True
        self.remote.get_guild = lambda snowflake: self.guild if snowflake == 54 else None
        self.remote.get_channel = lambda snowflake: self.text if snowflake == 55 else None

    async def test_pycord_dispatch_keeps_sdk_tasks_separate_from_pult_workers(self):
        import asyncio

        ready = asyncio.Event()
        async def idle_worker():
            await asyncio.Event().wait()

        self.remote._connection.user = SimpleNamespace(id=self.config.bot_id)
        self.remote._audio_pump = idle_worker
        self.remote._recognition_loop = idle_worker
        self.remote._follow_loop = idle_worker
        self.remote._safe_reconcile = AsyncMock(side_effect=ready.set)
        self.remote.dispatch("ready")
        await asyncio.wait_for(ready.wait(), timeout=1)
        self.assertIsInstance(self.remote._tasks, set)
        workers = tuple(self.remote._pult_tasks)
        self.assertEqual(len(workers), 3)
        self.assertTrue(all(not task.done() for task in workers))
        ready.clear()
        self.remote.dispatch("ready")
        await asyncio.wait_for(ready.wait(), timeout=1)
        self.assertEqual(tuple(self.remote._pult_tasks), workers)
        await self.remote.close()
        self.assertTrue(all(task.cancelled() for task in workers))

    async def test_shutdown_disconnects_late_voice_connect_without_a_sink(self):
        import asyncio

        self.muzon.voice = SimpleNamespace(channel=self.room)
        entered, release = asyncio.Event(), asyncio.Event()
        connect = self.room.connect
        connected = []

        async def late_connect(**kwargs):
            entered.set()
            await release.wait()
            transport = await connect(**kwargs)
            connected.append(transport)
            return transport

        self.room.connect = late_connect
        pending = asyncio.create_task(self.remote._reconcile())
        await asyncio.wait_for(entered.wait(), timeout=1)
        try:
            await asyncio.wait_for(self.remote.close(), timeout=1)
        finally:
            release.set()
        await asyncio.wait_for(pending, timeout=1)
        self.assertTrue(self.remote.is_closed())
        self.assertIsNone(self.guild.voice_client, "shutdown must disconnect late voice")
        self.assertIsNone(connected[0].sink)
        self.assertFalse(self.remote.allowed_user_ids)
        await asyncio.wait_for(self.remote.close(), timeout=1)

    async def test_cancelled_close_can_be_retried_without_reopening_capture(self):
        import asyncio

        entered = asyncio.Event()
        async def first_close_blocks():
            if not entered.is_set():
                entered.set()
                await asyncio.Event().wait()

        self.remote.http.close = AsyncMock(side_effect=first_close_blocks)
        first = asyncio.create_task(self.remote.close())
        await asyncio.wait_for(entered.wait(), timeout=1)
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        self.assertFalse(self.remote.is_closed())
        await asyncio.wait_for(self.remote.close(), timeout=1)
        self.assertTrue(self.remote.is_closed())
        self.assertFalse(self.remote._gateway_available)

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
        from dataclasses import replace
        self.muzon.voice = SimpleNamespace(channel=self.room)
        await self.remote._reconcile()
        with self.assertLogs("ds_pult.discord_bot", "INFO") as logs:
            await self.remote._relay(self.user.id, "skip", self.remote.generation)
        self.assertIn("recognized skip; no Discord message sent", "\n".join(logs.output))
        self.text.send.assert_not_awaited()

        # Directly mutating an otherwise invalid configuration cannot add
        # a network or text-send path to the preview adapter.
        self.remote.config = replace(self.config, dry_run=False)
        before = self.remote.generation
        with self.assertNoLogs("ds_pult.discord_bot", "INFO"):
            await self.remote._relay(self.guest.id, "skip", before)
            await self.remote._relay(self.user.id, "skip", before - 1)
        with self.assertLogs("ds_pult.discord_bot", "INFO"):
            await self.remote._relay(self.user.id, "skip", before)
        self.text.send.assert_not_awaited()

    async def test_play_title_is_never_logged_by_the_connected_adapter(self):
        from dataclasses import replace
        self.muzon.voice = SimpleNamespace(channel=self.room)
        await self.remote._reconcile()
        title = "это да это нет"
        with self.assertLogs("ds_pult.discord_bot", "INFO") as logs:
            await self.remote._relay(self.user.id, "play", self.remote.generation, title)
        joined = "\n".join(logs.output)
        self.assertIn("recognized play; no Discord message sent", joined)
        self.assertNotIn(title, joined)

        self.remote.config = replace(self.config, preview_print_track_title=True)
        with self.assertLogs("ds_pult.discord_bot", "INFO") as logs:
            await self.remote._relay(self.user.id, "play", self.remote.generation, title)
        self.assertNotIn(title, "\n".join(logs.output))
        self.text.send.assert_not_awaited()

    async def test_playlist_control_is_logged_separately_and_never_sent(self):
        self.muzon.voice = SimpleNamespace(channel=self.room)
        await self.remote._reconcile()
        with self.assertLogs("ds_pult.discord_bot", "INFO") as logs:
            await self.remote._relay(self.user.id, "playlist_next", self.remote.generation)
        self.assertIn("recognized playlist_next; no Discord message sent", "\n".join(logs.output))
        self.text.send.assert_not_awaited()

    async def test_live_follow_cannot_capture_outside_approved_voice(self):
        from dataclasses import replace
        from ds_pult.config import MUZON_REQUEST_CHANNEL_ID, TRUSTED_PULT_BOT_ID
        from ds_pult.discord_bot import make_client
        cfg = replace(self.config, dry_run=False, follow_muzon=True, voice_channel_ids=frozenset({self.second.id}),
                      request_channel_id=MUZON_REQUEST_CHANNEL_ID, bot_id=TRUSTED_PULT_BOT_ID)
        remote = make_client(cfg, None)
        self.addAsyncCleanup(remote.close)
        remote.get_guild = self.remote.get_guild
        self.guild._voice_state_for = lambda uid: self.muzon.voice if uid == self.muzon.id else None
        self.guild.get_channel = lambda cid: next((c for c in self.guild.voice_channels if c.id == cid), None)
        self.muzon.voice = SimpleNamespace(channel=self.room)
        self.assertIsNone(remote._candidate_room())
        self.muzon.voice = SimpleNamespace(channel=self.second)
        self.assertIs(remote._candidate_room(), self.second)

    async def test_preview_follow_keeps_existing_outside_list_behavior(self):
        from dataclasses import replace
        self.remote.config = replace(self.config, follow_muzon=True, voice_channel_ids=frozenset({self.second.id}))
        self.muzon.voice = SimpleNamespace(channel=self.room)
        self.assertIs(self.remote._expected_room(), self.room)
        await self.remote._reconcile()
        await self.remote._relay(self.user.id, "skip", self.remote.generation)
        self.assertEqual(self.remote._pipeline_diag["relay_preview"], 1)
        self.text.send.assert_not_awaited()

    async def test_explicit_follow_any_voice_only_in_configured_guild(self):
        from dataclasses import replace
        self.remote.config = replace(self.config, follow_muzon=True, voice_channel_ids=frozenset())
        self.room.id = 777
        self.second.id = 888
        self.muzon.guild = self.guild
        self.muzon.voice = SimpleNamespace(channel=self.room)
        await self.remote._reconcile()
        self.assertIs(self.guild.voice_client.channel, self.room)
        old_sink = self.guild.voice_client.sink
        self.muzon.voice.channel = self.second
        await self.remote.on_voice_state_update(self.muzon, SimpleNamespace(channel=self.room), SimpleNamespace(channel=self.second))
        self.assertIs(self.guild.voice_client.channel, self.second)
        old_sink.write(SimpleNamespace(pcm=bytes(3840)), self.user)
        self.assertTrue(self.remote._frames.empty())
        self.muzon.voice = None
        await self.remote.on_voice_state_update(self.muzon, SimpleNamespace(channel=self.second), SimpleNamespace(channel=None))
        self.assertIsNone(self.guild.voice_client)
        self.remote.get_guild = lambda _: None
        self.assertIsNone(self.remote._expected_room())

    async def test_follow_still_rejects_stage_and_empty_consents(self):
        from dataclasses import replace
        self.remote.config = replace(self.config, follow_muzon=True, voice_channel_ids=frozenset(), opted_in_user_ids=frozenset())
        self.muzon.voice = SimpleNamespace(channel=self.room)
        await self.remote._reconcile()
        self.assertFalse(self.remote.allowed_user_ids)
        self.assertIsNone(self.guild.voice_client.sink)
        self.muzon.voice.channel = SimpleNamespace(id=999)  # Not an ordinary voice channel.
        await self.remote._reconcile()
        self.assertIsNone(self.guild.voice_client)

    async def test_unconsenting_join_immediately_invalidates_then_resumes(self):
        from dataclasses import replace
        self.remote.config = replace(self.config, follow_muzon=True)
        self.muzon.voice = SimpleNamespace(channel=self.room)
        await self.remote._reconcile()
        sink = self.guild.voice_client.sink
        sink.write(SimpleNamespace(pcm=bytes(3840)), self.user)
        self.guest.guild = self.guild
        self.room.members.append(self.guest)
        await self.remote.on_voice_state_update(self.guest, SimpleNamespace(channel=None), SimpleNamespace(channel=self.room))
        self.assertFalse(self.remote.allowed_user_ids)
        self.assertTrue(self.remote._frames.empty())
        self.assertIsNone(self.guild.voice_client.sink)
        sink.write(SimpleNamespace(pcm=bytes(3840)), self.user)
        self.assertTrue(self.remote._frames.empty())
        self.room.members.remove(self.guest)
        await self.remote.on_voice_state_update(self.guest, SimpleNamespace(channel=self.room), SimpleNamespace(channel=None))
        self.assertTrue(self.remote.allowed_user_ids)

    async def test_uncached_roster_rest_resolves_opted_in_and_cold_muzon(self):
        self.muzon.voice = SimpleNamespace(channel=self.room)
        uncached = {uid: self.cached.pop(uid) for uid in (42, 43, 52)}
        self.room.members = [self.bot]
        self.room.voice_only = {
            uid: SimpleNamespace(channel=self.room, deaf=False, self_deaf=False)
            for uid in uncached
        }
        self.guild.fetch_member = AsyncMock(side_effect=uncached.get)
        await self.remote._reconcile()
        self.assertEqual(self.remote.allowed_user_ids, {42, 43})
        self.assertEqual(self.guild.fetch_member.await_count, 3)
        sink = self.guild.voice_client.sink
        chunk = SimpleNamespace(pcm=bytes(3840))
        for source in (discord.Object(id=44), discord.Object(id=52), discord.Object(id=53), None):
            sink.write(chunk, source)
        self.assertTrue(self.remote._frames.empty())
        sink.write(chunk, discord.Object(id=42))
        sink.write(chunk, discord.Object(id=43))
        self.assertEqual(self.remote._frames.get_nowait()[1], 42)
        self.assertEqual(self.remote._frames.get_nowait()[1], 43)
        self.assertEqual(self.guild.fetch_member.await_count, 3)

    async def test_uncached_bystander_without_event_stops_before_asr(self):
        import asyncio
        from unittest.mock import Mock

        self.muzon.voice = SimpleNamespace(channel=self.room)
        self.remote.engine = Mock()
        self.remote.engine.tick.return_value = []
        await self.remote._reconcile()
        self.guild.voice_client.sink.write(SimpleNamespace(pcm=bytes(3840)), self.user)
        self.cached.pop(44)
        self.room.voice_only[44] = SimpleNamespace(channel=self.room)
        task = asyncio.create_task(self.remote._audio_pump())
        try:
            await asyncio.sleep(0.08)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.remote.engine.feed.assert_not_called()
        self.assertFalse(self.remote.allowed_user_ids)
        with self.assertNoLogs("ds_pult.discord_bot", "INFO"):
            await self.remote._relay(self.user.id, "skip", self.remote.generation)
        self.remote._voice_diag_time = -20
        with self.assertLogs("ds_pult.discord_bot", "INFO") as logs:
            await self.remote._reconcile()
        self.assertIn("state=waiting_member_identity", "\n".join(logs.output))
        self.assertIsNone(self.guild.voice_client.sink)

    async def test_room_change_during_rest_lookup_cannot_authorize_stale_audio(self):
        import asyncio

        self.muzon.voice = SimpleNamespace(channel=self.room)
        removed = self.cached.pop(42)
        started, changed = asyncio.Event(), asyncio.Event()

        async def fetch(user_id):
            self.assertEqual(user_id, 42)
            started.set()
            await changed.wait()
            return removed

        self.guild.fetch_member = AsyncMock(side_effect=fetch)
        task = asyncio.create_task(self.remote._reconcile())
        await started.wait()
        self.muzon.voice.channel = self.second
        changed.set()
        await task
        self.assertFalse(self.remote.allowed_user_ids)
        self.assertIsNone(self.guild.voice_client)

    async def test_exact_consent_role_supersedes_manual_ids_and_can_be_revoked(self):
        from dataclasses import replace
        from time import monotonic

        self.muzon.voice = SimpleNamespace(channel=self.room)
        role = SimpleNamespace(id=70, name="Чупеп", managed=False)
        self.guild.roles = [role]
        self.user.roles = [role]
        self.other.roles = []
        self.remote.config = replace(self.config, consent_role_name="Чупеп")
        await self.remote._reconcile()
        self.assertIsNone(self.guild.voice_client.sink)
        self.assertFalse(self.remote.allowed_user_ids)
        self.other.roles = [role]
        self.remote._role_checks.clear()
        await self.remote._reconcile()
        self.assertEqual(self.remote.allowed_user_ids, {42, 43})
        old_sink = self.guild.voice_client.sink
        self.remote._role_checks[43] = (True, monotonic() - 21)
        with self.assertNoLogs("ds_pult.discord_bot", "INFO"):
            await self.remote._relay(43, "skip", self.remote.generation)
        self.other.roles = []
        await self.remote._reconcile()
        self.assertIsNone(self.guild.voice_client.sink)
        old_sink.write(SimpleNamespace(pcm=bytes(3840)), discord.Object(id=43))
        self.assertTrue(self.remote._frames.empty())

    async def test_missing_duplicate_default_and_replaced_consent_role_fail_closed(self):
        from dataclasses import replace

        self.muzon.voice = SimpleNamespace(channel=self.room)
        self.remote.config = replace(self.config, consent_role_name="Чупеп")
        self.guild.roles = []
        await self.remote._reconcile()
        self.assertFalse(self.remote.allowed_user_ids)
        default = SimpleNamespace(id=self.guild.id, name="Чупеп", managed=False)
        self.guild.roles = [default]
        await self.remote._reconcile()
        self.assertFalse(self.remote.allowed_user_ids)
        first = SimpleNamespace(id=70, name="Чупеп", managed=False)
        second = SimpleNamespace(id=71, name="Чупеп", managed=False)
        self.guild.roles = [first, second]
        await self.remote._reconcile()
        self.assertFalse(self.remote.allowed_user_ids)
        self.guild.roles = [first]
        self.user.roles = self.other.roles = [first]
        await self.remote._reconcile()
        self.assertEqual(self.remote.allowed_user_ids, {42, 43})
        self.guild.roles = [second]
        self.user.roles = self.other.roles = [second]
        with self.assertNoLogs("ds_pult.discord_bot", "INFO"):
            await self.remote._relay(42, "skip", self.remote.generation)
        await self.remote._reconcile()
        self.assertFalse(self.remote.allowed_user_ids)

    async def test_role_lookup_failure_revokes_cached_consent_before_its_expiry(self):
        from dataclasses import replace
        from time import monotonic

        self.muzon.voice = SimpleNamespace(channel=self.room)
        role = SimpleNamespace(id=70, name="Чупеп", managed=False)
        self.guild.roles = [role]
        self.user.roles = self.other.roles = [role]
        self.remote.config = replace(self.config, consent_role_name="Чупеп")
        await self.remote._reconcile()
        self.assertEqual(self.remote.allowed_user_ids, {42, 43})
        self.remote._role_checks[42] = (True, monotonic() - 11)
        self.guild.fetch_member = AsyncMock(side_effect=TimeoutError)
        await self.remote._reconcile()
        self.assertIsNone(self.guild.voice_client.sink)
        self.assertFalse(self.remote.allowed_user_ids)

    async def test_actual_overflow_purges_accepted_frames_without_feeding(self):
        import asyncio
        from queue import Queue
        from unittest.mock import Mock

        self.muzon.voice = SimpleNamespace(channel=self.room)
        await self.remote._reconcile()
        self.remote.engine = Mock()
        self.remote._frames = Queue(maxsize=2)
        sink = self.guild.voice_client.sink
        for _ in range(3):
            sink.write(SimpleNamespace(pcm=bytes(3840)), self.user)
        with patch("ds_pult.discord_bot.asyncio.sleep", AsyncMock(side_effect=asyncio.CancelledError)):
            with self.assertRaises(asyncio.CancelledError):
                await self.remote._audio_pump()
        self.assertEqual(self.remote._voice_diag_callbacks, 3)
        self.assertEqual(self.remote._voice_diag_queued, 2)
        stats = self.remote._pipeline_diag
        self.assertEqual((stats["full_pcm"], stats["overflow_flushes"], stats["overflow_purged_pcm"]), (1, 1, 2))
        self.assertEqual((stats["fed_pcm"], stats["batch_overflow_pcm"]), (0, 0))
        self.remote.engine.feed.assert_not_called()
        self.remote.engine.tick.assert_not_called()
        self.assertTrue(self.remote._frames.empty())

    async def test_intake_age_and_invalidation_are_distinct(self):
        import time

        self.muzon.voice = SimpleNamespace(channel=self.room)
        await self.remote._reconcile()
        sink = self.guild.voice_client.sink
        for _ in range(5):
            sink.write(SimpleNamespace(pcm=bytes(3840)), self.user)
        self.remote._admit_audio()
        self.assertEqual(self.remote._staged_pcm, 5)
        gen, uid, seen, pcm = sink.generation, self.user.id, time.monotonic(), bytes(3840)
        self.remote._frames.put_nowait((gen, uid, seen - .6, pcm))
        self.remote._frames.put_nowait((gen-1, uid, seen, pcm))
        self.remote._frames.put_nowait((gen, uid, seen, pcm))
        self.remote._admit_audio()
        self.assertEqual(self.remote._staged_pcm, 0)
        sink.write(SimpleNamespace(pcm=bytes(3840)), self.user)
        sink.write(SimpleNamespace(pcm=bytes(3840)), self.user)
        self.remote._invalidate()
        t = self.remote._pipeline_diag
        self.assertEqual(self.remote._voice_diag_queued, 7)
        self.assertEqual((t["fed_pcm"], t["stale_pcm"], t["wrong_generation_pcm"], t["invalidation_purged_pcm"]), (0, 1, 1, 2))
        self.assertEqual(t["continuity_purged_pcm"], 6)
        self.assertGreaterEqual(t["ingress_age_max_ms"], 590)

    async def test_midbatch_loss_classifies_only_unprocessed_tail_and_suppressed_commands(self):
        import time
        from ds_pult.discord_bot import _Window
        from unittest.mock import Mock

        for reason in ("overflow", "generation"):
            with self.subTest(reason=reason):
                engine = self.remote.engine = Mock()
                gen = self.remote.generation
                epoch = self.remote._worker_epoch = (gen, self.remote._loss_epoch)
                self.remote._worker_generation = gen
                now = time.monotonic()
                work = _Window(epoch, ((42, now, bytes(3840)),) * 3, now, now, None)

                def interrupted_feed(*args, **kwargs):
                    if reason == "overflow":
                        with self.remote._intake_lock:
                            self.remote._begin_loss_locked(reason)
                    else:
                        self.remote._invalidate()
                    return [(42, "skip", None)]

                engine.feed.side_effect = interrupted_feed
                before = self.remote._pipeline_diag.copy()
                self.assertEqual(self.remote._recognize(work, None)[0], [])
                engine.feed.assert_called_once()
                engine.reset.assert_called_once_with()
                engine.tick.assert_not_called()
                d = self.remote._pipeline_diag - before
                self.assertEqual((d["fed_pcm"], d["commands_produced"], d[f"commands_lost_{reason}"]), (1, 1, 1))
                self.assertEqual(d[f"batch_{reason}_pcm"], 2)
                self.assertEqual(d["overflow_purged_pcm"] + d["invalidation_purged_pcm"], 0)

    async def test_post_tick_overflow_suppresses_command_and_discards_state(self):
        import time
        from ds_pult.discord_bot import _Window
        from unittest.mock import Mock
        engine = self.remote.engine = Mock()
        gen = self.remote.generation
        epoch = self.remote._worker_epoch = (gen, self.remote._loss_epoch)
        self.remote._worker_generation = gen
        now = time.monotonic()
        work = _Window(epoch, (), now, now, None)

        def tick(**kwargs):
            with self.remote._intake_lock:
                self.remote._begin_loss_locked("overflow")
            return [(42, "skip", None)]

        engine.tick.side_effect = tick
        self.assertEqual(self.remote._recognize(work, None)[0], [])
        engine.reset.assert_called_once_with()
        self.assertEqual(self.remote._pipeline_diag["commands_lost_overflow"], 1)
        self.assertEqual(self.remote._pipeline_diag["batch_overflow_pcm"], 0)

    async def test_utterance_and_exact_decoder_timing_are_content_free(self):
        import re
        import struct

        secret = "neverlogthistitle"
        sample_uid = 918273645
        sample = struct.pack("<h", 900) * 2400
        now = [0.0]
        output = [None]
        engine = self.remote.engine = SpeechEngine(
            "unused", wake_phrase="чупеп", decoder=lambda *_: output[0], _clock=lambda: now[0]
        )

        def result(text, conf=.99):
            return {"text": text, "result": [{"word": word, "conf": conf} for word in text.split()]}

        cases = [result(""), {"text": secret, "result": []}, result(secret, .1),
                 result(secret), result("чупеп"), result("скип"), result("чупеп " + secret)]
        emitted = []
        for i, current in enumerate(cases, 1):
            output[0] = current
            engine.feed(sample_uid, sample)
            now[0] += .5
            with patch("ds_pult.recognizer.time.perf_counter_ns", side_effect=[1000, 1000 + i * 1_000_000]):
                emitted.extend(engine.tick())
        engine.feed(sample_uid, sample[:32])
        now[0] += .5
        engine.tick()
        self.assertEqual(emitted, [(sample_uid, "skip", None)])
        d = engine.diagnostic_counts()
        self.assertEqual((d["utterance_finalized"], d["too_short"], d["decode_calls"], d["decode_ended"]), (8, 1, 7, 7))
        self.assertEqual((d["decode_last_ms"], d["decode_max_ms"]), (7, 7))
        for field in ("empty_decode", "bad_word_metadata", "low_or_invalid_confidence", "wake_mismatch", "wake_armed", "no_match"):
            self.assertEqual(d[field], 1, field)
        self.assertTrue(all(type(v) is int for v in d.values()))
        with self.assertLogs("ds_pult.discord_bot", "INFO") as logs:
            self.remote._voice_diagnostic("eligible")
            self.remote._voice_diagnostic("eligible")
        self.assertEqual(len(logs.records), 3)  # voice, recognition and delivery; never per frame.
        self.assertIn("Delivery diagnostic: mode=preview", logs.output[2])
        self.assertRegex(logs.output[1], r"\bdecode_last_ms=7\b")
        for value in (secret, str(sample_uid), "чупеп", "скип"):
            self.assertNotIn(value, " ".join(logs.output))
        self.assertTrue(all(re.fullmatch(r"[a-z_]+=[0-9]+", field)
                            for field in logs.records[1].getMessage().split(": ", 1)[1].split()))
        self.remote._voice_diag_time = -20
        # Even a corrupted nonnumeric metric value cannot turn the aggregate into a text sink.
        with patch.object(engine, "diagnostic_counts", return_value={"decode_calls": secret, secret: 5}):
            with self.assertLogs("ds_pult.discord_bot", "INFO") as logs:
                self.remote._voice_diagnostic("eligible")
        self.assertNotIn(secret, " ".join(logs.output))

    async def test_decoder_exception_still_propagates_with_only_numeric_telemetry(self):
        now = [0.]
        def fail(*_):
            raise ValueError("fixture sentinel")
        engine = SpeechEngine("unused", decoder=fail, _clock=lambda: now[0])
        engine.feed(42, struct.pack("<h", 1000) * 2400)
        now[0] = .5
        with self.assertRaisesRegex(ValueError, "fixture sentinel"):
            engine.tick()
        d = engine.diagnostic_counts()
        self.assertEqual((d["decode_calls"], d["decode_ended"], d["decode_errors"]), (1, 1, 1))
        self.assertNotIn("fixture sentinel", str(d))

    async def test_relay_diagnostic_preserves_rejection_precedence_and_preview_gate(self):
        self.muzon.voice = SimpleNamespace(channel=self.room)
        await self.remote._reconcile()
        gen = self.remote.generation
        with self.assertNoLogs("ds_pult.discord_bot", "INFO"):
            await self.remote._relay(42, "bogus", gen)
            await self.remote._relay(42, "skip", gen - 1)
            self.remote._gateway_available = False
            await self.remote._relay(42, "skip", gen)
            self.remote._gateway_available = True
            with self.remote._intake_lock:
                self.remote._begin_loss_locked("overflow")
            await self.remote._relay(42, "skip", gen)
            self.remote._admit_audio()
            with patch.object(self.remote, "_expected_room", return_value=None):
                await self.remote._relay(42, "skip", gen)
            await self.remote._relay(44, "skip", gen)
            await self.remote._relay(42, "skip", gen, "fixture query")
        with self.assertLogs("ds_pult.discord_bot", "INFO"):
            await self.remote._relay(42, "skip", gen)
        d = self.remote._pipeline_diag
        self.assertEqual(d["relay_input"], 2)
        for field in ("relay_generation", "relay_offline", "relay_overflow", "relay_voice", "relay_consent", "relay_preview"):
            self.assertEqual(d[field], 1, field)
        self.text.send.assert_not_awaited()

    async def test_diagnostics_separate_callback_from_eligible_pcm(self):
        self.muzon.voice = SimpleNamespace(channel=self.room)
        with self.assertLogs("ds_pult.discord_bot", level="INFO") as logs:
            await self.remote._reconcile()
            sink = self.guild.voice_client.sink
            chunk = SimpleNamespace(pcm=bytes(3840))
            sink.write(chunk, None)
            sink.write(chunk, self.user)
            self.remote._voice_diag_time = -20
            await self.remote._reconcile()
        combined = "\n".join(logs.output)
        self.assertIn("state=eligible", combined)
        self.assertIn("receive callback registered", combined)
        self.assertIn("callbacks=2 queued_pcm=1", combined)
        self.assertEqual(self.remote._frames.qsize(), 1)


if __name__ == "__main__":
    unittest.main()

