"""Live follow against Pycord's actual guild cache, with fake voice and text I/O."""
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

try:
    import discord
except ImportError:
    discord = None

from ds_pult.config import Config, MUZON_REQUEST_CHANNEL_ID, TRUSTED_PULT_BOT_ID
from ds_pult.protocol import decode_skip

GUILD, OLD, NEW, STAGE, MUZON, HUMAN, OTHER, ROLE = range(901234561, 901234569)


if discord is not None:
    class VoiceRoom(discord.VoiceChannel):
        async def connect(self, *, cls, timeout):
            assert cls is not None and timeout == 12
            transport = VoiceTransport(self)
            self._state._add_voice_client(self.guild.id, transport)
            self.guild._update_voice_state({"user_id": str(TRUSTED_PULT_BOT_ID)}, self.id)
            return transport

    class TextTarget(discord.TextChannel):
        def permissions_for(self, member):
            assert member is self.guild.me
            return discord.Permissions(view_channel=True, send_messages=True, embed_links=True)

    class VoiceTransport:
        def __init__(self, room):
            self.channel, self.sink = room, None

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
            guild = self.channel.guild
            guild._state._remove_voice_client(guild.id)
            guild._update_voice_state({"user_id": str(TRUSTED_PULT_BOT_ID)}, None)


@unittest.skipIf(discord is None, "Install the project's pinned Pycord to test its Discord adapter")
class LiveFollowVoiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from ds_pult.discord_bot import make_client

        config = Config.from_env({
            "DISCORD_TOKEN": "fixture-live-follow-not-a-credential",
            "PULT_BOT_ID": str(TRUSTED_PULT_BOT_ID),
            "MUZON_BOT_ID": str(MUZON),
            "DISCORD_GUILD_ID": str(GUILD),
            "REQUEST_CHANNEL_ID": str(MUZON_REQUEST_CHANNEL_ID),
            "FOLLOW_MUZON": "true",
            "ALLOWED_VOICE_CHANNEL_IDS": "",
            "CONSENT_ROLE_NAME": "Чупеп",
            "DRY_RUN": "false",
        })
        self.remote = make_client(config, None)
        self.addAsyncCleanup(self.remote.close)
        self.remote.is_ready = lambda: True
        state = self.remote._connection
        me = SimpleNamespace(id=TRUSTED_PULT_BOT_ID, bot=True, roles=[])
        state.user = me
        self.guild = discord.Guild(state=state, data={"id": str(GUILD), "name": "fixture"})
        state._add_guild(self.guild)
        self.guild._add_member(me)
        role = SimpleNamespace(id=ROLE, name="Чупеп", managed=False)
        self.guild._roles[ROLE] = role
        self.muzon = SimpleNamespace(id=MUZON, guild=self.guild, bot=True, roles=[])
        self.user = SimpleNamespace(id=HUMAN, guild=self.guild, bot=False, roles=[role])
        self.guest = SimpleNamespace(id=OTHER, guild=self.guild, bot=False, roles=[])
        self.guild._add_member(self.user)
        self.guild._add_member(self.guest)
        self.members = {member.id: member for member in (self.muzon, self.user, self.guest)}

        async def fetch(guild, uid):
            assert guild is self.guild
            return self.members.get(uid)

        self.fetch = self.enterContext(patch.object(discord.Guild, "fetch_member", autospec=True, side_effect=fetch))
        self.send = self.enterContext(patch.object(TextTarget, "send", autospec=True))
        self.target = self.add_channel(TextTarget, MUZON_REQUEST_CHANNEL_ID)
        self.old = self.add_channel(VoiceRoom, OLD)
        self.place(self.user, self.old)

    def add_channel(self, cls, cid, *, guild=None):
        guild = self.guild if guild is None else guild
        kind = (discord.ChannelType.text if cls is TextTarget else discord.ChannelType.stage_voice
                if cls is discord.StageChannel else discord.ChannelType.voice)
        room = cls(guild=guild, state=guild._state,
                   data={"id": str(cid), "name": "fixture", "type": kind.value})
        guild._add_channel(room)
        return room

    def place(self, member, room):
        _, before, after = self.guild._update_voice_state(
            {"user_id": str(member.id)}, None if room is None else room.id,
        )
        return before, after

    async def relay(self):
        await self.remote._relay(self.user.id, "skip", self.remote.generation)

    async def test_new_channel_move_discards_old_queue_and_never_retargets_in_flight_item(self):
        self.place(self.muzon, self.old)
        self.assertIsNone(self.guild.get_member(MUZON))  # Cold bot identity can be verified by REST.
        await self.remote._reconcile()
        self.assertIs(self.guild.voice_client.channel, self.old)
        self.assertIn(self.muzon.id, [call.args[1] for call in self.fetch.call_args_list])
        old_sink = self.guild.voice_client.sink
        self.assertIsNotNone(old_sink)
        await self.relay()
        old_item = self.remote._relay_queue.get_nowait()
        self.remote._relay_queue.task_done()
        await self.relay()  # A second item is still in the local queue when Muzon moves.

        new = self.add_channel(VoiceRoom, NEW)
        self.place(self.user, new)
        before, after = self.place(self.muzon, new)
        self.assertIs(self.remote._expected_room(), new)
        # Even before on_voice_state_update runs, the actual current voice differs.
        await self.remote._send_one_relay(old_item)
        self.send.assert_not_awaited()
        self.assertEqual(self.remote._pipeline_diag["relay_voice"], 1)
        await self.remote.on_voice_state_update(self.muzon, before, after)
        self.assertIs(self.guild.voice_client.channel, new)
        self.assertIsNotNone(self.guild.voice_client.sink)
        self.assertTrue(self.remote._relay_queue.empty())
        self.assertGreater(self.remote.generation, old_item.generation)
        old_sink.write(SimpleNamespace(pcm=bytes(3840)), self.user)
        self.assertTrue(self.remote._frames.empty())
        await self.remote._send_one_relay(old_item)
        self.send.assert_not_awaited()

        await self.relay()
        item = self.remote._relay_queue.get_nowait()
        self.remote._relay_queue.task_done()
        await self.remote._send_one_relay(item)
        self.send.assert_awaited_once()
        (target, content), kwargs = self.send.await_args
        self.assertIs(target, self.target)
        packet = decode_skip(content, kwargs["embed"].footer.text)
        self.assertEqual((packet.guild_id, packet.voice_channel_id, packet.user_id), (GUILD, NEW, HUMAN))
        self.assertEqual(self.remote._pipeline_diag["send_accepted"], 1)

    async def test_gateway_aba_clears_old_generation_before_scheduled_handlers_can_run(self):
        self.place(self.muzon, self.old)
        await self.remote._reconcile()
        new = self.add_channel(VoiceRoom, NEW)
        me = self.guild.me
        me.guild = self.guild
        for member in (self.muzon, me, self.user):
            with self.subTest(member=member.id):
                await self.relay()
                item = self.remote._relay_queue.get_nowait()
                self.remote._relay_queue.task_done()
                await self.relay()
                delayed = AsyncMock()
                with patch.object(self.remote, "on_voice_state_update", delayed):
                    # Cache changes and dispatch calls run inline before any
                    # coroutine scheduled by the actual Pycord Client gets time.
                    for room in (new, self.old):
                        self.remote.dispatch("voice_state_update", member, *self.place(member, room))
                    self.assertIs(self.remote._expected_room(), self.old)
                    delayed.assert_not_awaited()
                    self.assertTrue(self.remote._relay_queue.empty())
                    self.assertGreater(self.remote.generation, item.generation)
                    await self.remote._send_one_relay(item)
                    self.send.assert_not_awaited()
                    self.assertEqual(delayed.await_count, 2)
                await self.remote._reconcile()
                self.assertIsNotNone(self.guild.voice_client.sink)

    async def test_gateway_loss_revokes_admission_before_scheduled_event_runs(self):
        self.place(self.muzon, self.old)
        await self.remote._reconcile()
        await self.relay()
        item = self.remote._relay_queue.get_nowait()
        self.remote._relay_queue.task_done()
        await self.relay()
        delayed = AsyncMock()
        with patch.object(self.remote, "on_disconnect", delayed):
            self.remote.dispatch("disconnect")
            delayed.assert_not_awaited()
            self.assertFalse(self.remote._gateway_available)
            self.assertTrue(self.remote._relay_queue.empty())
            await self.remote._send_one_relay(item)
            delayed.assert_awaited_once()
        self.send.assert_not_awaited()

    async def test_unknown_wrong_bot_and_role_veto_do_not_open_recording_or_send(self):
        self.place(self.muzon, self.old)
        # A wrong-ID fetch cannot prove that the configured user is a bot.
        self.members[MUZON] = self.user
        await self.remote._reconcile()
        self.assertIsNone(self.guild.voice_client)
        self.assertIsNone(self.remote._expected_room())
        self.members[MUZON] = SimpleNamespace(id=MUZON, bot=False, roles=[])
        await self.remote._reconcile()
        self.assertIsNone(self.guild.voice_client)
        await self.relay()
        self.assertTrue(self.remote._relay_queue.empty())

        self.remote._roles.clear()
        self.members[MUZON] = self.muzon
        self.place(self.guest, self.old)
        await self.remote._reconcile()
        self.assertIs(self.guild.voice_client.channel, self.old)
        self.assertIsNone(self.guild.voice_client.sink)
        self.assertFalse(self.remote.allowed_user_ids)
        await self.relay()
        self.assertTrue(self.remote._relay_queue.empty())
        self.send.assert_not_awaited()

    async def test_stage_foreign_missing_and_replaced_voice_channel_fail_closed(self):
        self.place(self.muzon, self.old)
        await self.remote._reconcile()
        self.assertIsNotNone(self.guild.voice_client.sink)
        await self.relay()
        stale_item = self.remote._relay_queue.get_nowait()
        self.remote._relay_queue.task_done()

        # Same ID, but the voice state refers to a no-longer-current cache object.
        self.add_channel(VoiceRoom, OLD)
        self.assertIsNone(self.remote._candidate_room())
        await self.remote._send_one_relay(stale_item)
        self.send.assert_not_awaited()
        await self.remote._reconcile()
        self.assertIsNone(self.guild.voice_client)

        stage = self.add_channel(discord.StageChannel, STAGE)
        foreign_guild = discord.Guild(state=self.guild._state, data={"id": str(GUILD + 100), "name": "other"})
        foreign_room = self.add_channel(VoiceRoom, NEW, guild=foreign_guild)
        self.place(self.muzon, stage)
        self.assertIsNone(self.remote._candidate_room())
        self.guild._voice_state_for(MUZON).channel = foreign_room
        self.assertIsNone(self.remote._candidate_room())
        self.place(self.muzon, None)
        self.assertIsNone(self.remote._candidate_room())
        await self._assert_cannot_send()

    async def _assert_cannot_send(self):
        await self.remote._reconcile()
        self.assertIsNone(self.guild.voice_client)
        await self.relay()
        self.assertTrue(self.remote._relay_queue.empty())
        self.send.assert_not_awaited()
