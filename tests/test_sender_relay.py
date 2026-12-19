"""Offline sender contract tests. No real token, voice frames or Discord connection."""
import asyncio
from dataclasses import replace
import io
import logging
from types import SimpleNamespace
import time
import unittest
from unittest.mock import AsyncMock, patch

try:
    import discord
except ImportError:
    discord = None

from ds_pult import config as settings
from ds_pult.protocol import decode_relay


GUILD = 812345607
VOICE = 812345609
HUMAN = 812345611
MUZON = 812345613
GUEST = 812345617
ROLE = 812345619
TITLE = "Лунный Ёж Вторник"
ERROR_TEXT = "private-fixture-error-body"
FIXTURE_TOKEN = "private-fixture-placeholder"


def env():
    return {
        "DISCORD_TOKEN": FIXTURE_TOKEN,
        "PULT_BOT_ID": str(settings.TRUSTED_PULT_BOT_ID),
        "MUZON_BOT_ID": str(MUZON),
        "DISCORD_GUILD_ID": str(GUILD),
        "ALLOWED_VOICE_CHANNEL_IDS": str(VOICE),
        "REQUEST_CHANNEL_ID": str(settings.MUZON_REQUEST_CHANNEL_ID),
        "CONSENT_ROLE_NAME": "Чупеп",
    }


class SenderSettingsTests(unittest.TestCase):
    def test_preview_default_and_explicit_valid_live(self):
        self.assertTrue(settings.Config.from_env(env()).dry_run)
        no_target = env()
        del no_target["REQUEST_CHANNEL_ID"]
        self.assertTrue(settings.Config.from_env(no_target).dry_run)
        self.assertFalse(settings.Config.from_env(env() | {"DRY_RUN": "false"}).dry_run)
        for key, value in (("DRY_RUN", "typo"), ("REQUEST_CHANNEL_ID", ""),
                           ("REQUEST_CHANNEL_ID", "812345621"), ("PULT_BOT_ID", "812345623"),
                           ("PREVIEW_PRINT_TRACK_TITLE","true")):
            with self.subTest(key=key, value=value), self.assertRaises(settings.ConfigError):
                settings.Config.from_env(env() | {"DRY_RUN": "false", key: value})


class TextSink:
    """Only accepted outgoing transport in this test process."""
    def __init__(self, guild, channel_id):
        self.guild = guild
        self.id = channel_id
        self.type = discord.ChannelType.text
        self.permissions = SimpleNamespace(view_channel=True, send_messages=True, embed_links=True)
        self.send = AsyncMock(return_value=SimpleNamespace(id=812345625))

    def permissions_for(self, member):
        assert member is self.guild.me
        return self.permissions


@unittest.skipIf(discord is None, "Install the project's pinned Pycord to test the sender")
class SenderTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from ds_pult import discord_bot
        self.adapter = discord_bot
        config = settings.Config.from_env(env() | {"DRY_RUN":"false"})
        self.role = SimpleNamespace(id=ROLE, name="Чупеп", managed=False)
        self.me = SimpleNamespace(id=config.bot_id, bot=True, roles=[])
        self.user = SimpleNamespace(id=HUMAN, bot=False, roles=[self.role])
        self.guest = SimpleNamespace(id=GUEST, bot=False, roles=[])
        members = {m.id: m for m in (self.me, self.user, self.guest, SimpleNamespace(id=MUZON, bot=True))}
        self.guild = SimpleNamespace(id=GUILD, unavailable=False, me=self.me,
                                     roles=[self.role], get_member=members.get)
        self.room = SimpleNamespace(id=VOICE, guild=self.guild, voice_states={
            uid: object() for uid in (self.me.id, MUZON, HUMAN)
        })
        self.target = TextSink(self.guild, config.request_channel_id)
        self.guild.get_channel = lambda cid: self.target if cid == config.request_channel_id else None
        self.client = self.make_remote(config)
        self.enterContext(patch.object(discord, "TextChannel", TextSink))
        self.output = io.StringIO()
        logger = logging.getLogger("ds_pult")
        handler = logging.StreamHandler(self.output)
        previous = logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        self.addCleanup(logger.setLevel, previous)
        self.addCleanup(logger.removeHandler, handler)

    def make_remote(self, config):
        client = self.adapter.make_client(config, None)
        self.addAsyncCleanup(client.close)
        client._connection.user = self.me
        client.get_guild = lambda gid: self.guild if gid == GUILD else None
        client.is_ready = lambda: True
        client._expected_room = lambda: self.room
        client._voice_is_live = lambda room: room is self.room
        client._room_id = VOICE
        client._active_roster = frozenset(self.room.voice_states)
        client.allowed_user_ids = frozenset({HUMAN})
        client._role_identity = ROLE
        client._role_checks = {HUMAN:(True, time.monotonic())}
        client.http.request = AsyncMock(side_effect=AssertionError("network forbidden in test"))
        self.addCleanup(client.http.request.assert_not_awaited)
        return client

    @property
    def counts(self):
        return self.client._pipeline_diag

    async def enqueue(self, action="play", title=TITLE, *, uid=HUMAN):
        await self.client._relay(uid, action, self.client.generation, title,
                                 loss_epoch=self.client._loss_epoch, deadline=time.monotonic()+3)

    async def next_item(self, action="play", title=TITLE):
        await self.enqueue(action, title)
        return self.client._relay_queue.get_nowait()

    async def deliver(self, action="play", title=TITLE):
        await self.client._send_one_relay(await self.next_item(action, title))

    def diagnostic(self):
        self.client._voice_diag_time = -1.e15
        self.client._voice_diagnostic("eligible", allowed=1)
        return self.output.getvalue()

    def assert_private(self, output):
        for token in (TITLE, str(HUMAN), str(GUILD), str(VOICE), str(self.client.config.bot_id),
                      str(self.client.config.request_channel_id), FIXTURE_TOKEN, ERROR_TEXT):
            self.assertNotIn(token, output)

    async def test_three_receiver_messages_keep_human_separate_and_disable_mentions(self):
        for action, title, content in (("skip",None,"скип"), ("playlist_next",None,"дальше"),
                                       ("play",TITLE,TITLE)):
            with self.subTest(action=action):
                item = await self.next_item(action, title)
                attempts = self.target.send.await_count
                self.assertEqual(self.counts["send_attempt"], attempts)
                await self.client._send_one_relay(item)
                self.assertEqual(self.target.send.await_count, attempts+1)
                args, options = self.target.send.await_args
                message = args[0] if args else options["content"]
                self.assertEqual(message, content)
                self.assertEqual(options["allowed_mentions"].to_dict(), {"parse":[]})
                embed = options["embed"]
                self.assertIsInstance(embed, discord.Embed)
                payload = decode_relay(message, embed.footer.text)
                self.assertEqual(options["nonce"], payload.nonce)
                self.assertIs(options["enforce_nonce"], True)
                self.assertEqual((payload.command, payload.query, payload.guild_id,
                                  payload.voice_channel_id, payload.user_id),
                                 (action, title, GUILD, VOICE, HUMAN))
        self.assertEqual((self.counts["relay_queued"], self.counts["send_attempt"],
                          self.counts["send_accepted"]), (3,3,3))
        output = self.diagnostic()
        self.assertIn("Delivery diagnostic:", output)
        self.assertIn("send_accepted=3", output)
        self.assertRegex(output, r"Relay diagnostic: seq=[0-9]+ action=play stage=[a-z_]+")
        self.assert_private(output)

    async def test_preview_and_ineligible_requests_never_enter_sender_queue(self):
        live = self.client
        self.client = self.make_remote(replace(live.config, dry_run=True))
        await self.enqueue()
        self.assertEqual(self.counts["relay_preview"], 1)
        self.assertTrue(self.client._relay_queue.empty())
        self.target.send.assert_not_awaited()
        self.client = live
        await self.enqueue(uid=GUEST)
        await self.enqueue("skip", TITLE)
        await self.client._relay(HUMAN, "skip", self.client.generation-1, None)
        self.client._gateway_available = False
        await self.enqueue()
        self.client._gateway_available = True
        with self.client._intake_lock:
            self.client._begin_loss_locked("overflow")
        await self.enqueue()
        self.assertTrue(self.client._relay_queue.empty())
        self.target.send.assert_not_awaited()
        self.assertEqual(self.counts["send_attempt"], 0)

    async def test_queued_requests_recheck_consent_roster_and_generation(self):
        for transition in ("role revoked", "role verification expired", "new human joined", "generation changed",
                           "voice disconnected", "sender identity changed"):
            with self.subTest(transition=transition):
                item = await self.next_item()
                if transition == "role revoked":
                    self.client._role_checks[HUMAN] = (False, time.monotonic())
                elif transition == "role verification expired":
                    self.client._role_checks[HUMAN] = (True, time.monotonic()-90)
                elif transition == "new human joined":
                    self.room.voice_states[GUEST] = object()
                elif transition == "generation changed":
                    self.client.generation += 1
                elif transition == "voice disconnected":
                    self.client._voice_is_live = lambda room: False
                else:
                    self.client._connection.user = SimpleNamespace(id=GUEST, bot=True)
                await self.client._send_one_relay(item)
                self.target.send.assert_not_awaited()
                self.client._role_checks[HUMAN] = (True, time.monotonic())
                self.room.voice_states.pop(GUEST, None)
                self.client._voice_is_live = lambda room: room is self.room
                self.client._connection.user = self.me
        self.assertEqual(self.counts["send_attempt"], 0)

    async def test_queued_request_expires_even_if_room_and_consent_stay_valid(self):
        item = await self.next_item()
        future = time.monotonic() + 90
        self.client._role_checks[HUMAN] = (True, future)
        walltime = time.time() + 90
        with patch.object(self.adapter, "time", SimpleNamespace(monotonic=lambda: future, time=lambda: walltime)):
            await self.client._send_one_relay(item)
        self.target.send.assert_not_awaited()
        self.assertEqual(self.counts["send_attempt"], 0)

    async def test_live_room_must_be_explicitly_allowed_even_with_follow_enabled(self):
        self.client = self.make_remote(replace(self.client.config, follow_muzon=True,
                                               voice_channel_ids=frozenset({VOICE+4})))
        await self.enqueue()
        self.assertTrue(self.client._relay_queue.empty())
        self.assertEqual(self.counts["relay_voice"], 1)
        self.target.send.assert_not_awaited()
        self.assertEqual(self.counts["send_attempt"], 0)

    async def test_missing_wrong_guild_or_wrong_channel_type_never_falls_back(self):
        original = self.target
        extra = (None, SimpleNamespace(send=AsyncMock()),
                 TextSink(SimpleNamespace(id=GUILD+1, me=self.me), original.id),
                 TextSink(self.guild, original.id+1), TextSink(self.guild, original.id))
        extra[-1].type = discord.ChannelType.news
        for destination in extra:
            with self.subTest(kind=type(destination).__name__):
                self.guild.get_channel = lambda cid: destination
                await self.deliver()
                original.send.assert_not_awaited()
                if destination is not None:
                    destination.send.assert_not_awaited()
        self.assertEqual(self.counts["send_target"], len(extra))
        self.assertEqual(self.counts["send_attempt"], 0)

    async def test_missing_read_send_or_embed_permission_refuses_without_plain_text_fallback(self):
        for flag in ("view_channel", "send_messages", "embed_links"):
            with self.subTest(flag=flag):
                setattr(self.target.permissions, flag, False)
                await self.deliver()
                self.target.send.assert_not_awaited()
                setattr(self.target.permissions, flag, True)
        self.assertEqual(self.counts["send_permissions"], 3)
        self.assertEqual(self.counts["send_attempt"], 0)

    async def test_sdk_errors_remain_distinct_private_and_are_never_requeued(self):
        def response(status):
            return SimpleNamespace(status=status, reason="fixture")
        conditions = ((discord.Forbidden(response(403), ERROR_TEXT), "send_forbidden"),
                      (discord.NotFound(response(404), ERROR_TEXT), "send_not_found"),
                      (discord.HTTPException(response(400), ERROR_TEXT), "send_http_error"),
                      (discord.HTTPException(response(429), ERROR_TEXT), "send_rate_limited"),
                      (discord.HTTPException(response(503), ERROR_TEXT), "send_transport_unknown"),
                      (TimeoutError(ERROR_TEXT), "send_timeout_unknown"),
                      (OSError(ERROR_TEXT), "send_transport_unknown"))
        expected = {}
        for index, (error, counter) in enumerate(conditions,1):
            expected[counter] = expected.get(counter, 0) + 1
            with self.subTest(counter=counter):
                self.target.send.side_effect = error
                await self.deliver()
                self.assertEqual(self.counts[counter], expected[counter])
                self.assertEqual(self.target.send.await_count, index)
                self.assertTrue(self.client._relay_queue.empty())
                self.assertEqual(self.counts["send_accepted"], 0)
        self.assertEqual(self.counts["send_attempt"], len(conditions))
        output = self.diagnostic()
        for counter, n in expected.items():
            self.assertIn(f"{counter}={n}", output)
        self.assert_private(output)

    async def test_queue_is_bounded_and_full_queue_does_not_block_audio_or_send(self):
        queue = self.client._relay_queue
        self.assertGreater(queue.maxsize, 0)
        for _ in range(queue.maxsize):
            await self.enqueue()
        await asyncio.wait_for(self.enqueue(), timeout=1)
        self.assertEqual(queue.qsize(), queue.maxsize)
        self.assertEqual(self.counts["relay_queue_full"], 1)
        self.target.send.assert_not_awaited()

    async def test_pinned_sdk_serializes_one_envelope_with_nonce_and_no_mentions(self):
        # Exercise the actual Messageable.send / HTTPClient.send_message path. Its
        # final request method only collects JSON locally, never opens a connection.
        self.target._get_channel = AsyncMock(return_value=self.target)
        self.target._state = SimpleNamespace(
            http=self.client.http, allowed_mentions=discord.AllowedMentions.none(),
            create_message=lambda **_: SimpleNamespace(id=812345625),
        )
        self.target.send = discord.abc.Messageable.send.__get__(self.target)
        endpoint = AsyncMock(return_value={})
        with patch.object(self.client.http, "request", endpoint):
            await self.deliver()
        endpoint.assert_awaited_once()
        (route,), params = endpoint.await_args
        self.assertEqual((route.method, route.channel_id), ("POST", self.target.id))
        body = params["json"]
        self.assertEqual(body["content"], TITLE)
        self.assertEqual(body["allowed_mentions"], {"parse":[]})
        self.assertEqual(len(body["embeds"]), 1)
        payload = decode_relay(body["content"], body["embeds"][0]["footer"]["text"])
        self.assertEqual((body["nonce"], body["enforce_nonce"], payload.user_id),
                         (payload.nonce, True, HUMAN))
        self.assertEqual(self.counts["send_accepted"], 1)

    async def test_receiver_title_restriction_rejects_locally_without_rewriting(self):
        # Ordinary track name with markup rejected by Muzon's own title filter.
        title = "Трек #2"
        await self.enqueue("play", title)
        self.assertEqual(self.counts["send_receiver_format"], 1)
        self.assertTrue(self.client._relay_queue.empty())
        self.target.send.assert_not_awaited()
        self.assertNotIn(title, self.diagnostic())

    async def test_invalidation_drains_queued_deliveries_before_any_send(self):
        await self.enqueue("skip", None)
        await self.enqueue("playlist_next", None)
        self.client._invalidate()
        await asyncio.wait_for(self.client._relay_queue.join(), timeout=1)
        self.assertTrue(self.client._relay_queue.empty())
        self.assertEqual(self.counts["relay_generation"], 2)
        self.assertEqual(self.counts["send_attempt"], 0)
        self.target.send.assert_not_awaited()

    async def test_role_loss_in_flight_is_unknown_not_accepted_and_not_retried(self):
        began = asyncio.Event()
        async def hold(*args, **kwargs):
            began.set()
            await asyncio.Event().wait()
        self.target.send.side_effect = hold
        worker = asyncio.create_task(self.client._send_loop())
        try:
            await self.enqueue()
            await asyncio.wait_for(began.wait(), timeout=1)
            self.client._candidate_room = lambda: self.room
            self.client._safe_reconcile = AsyncMock()
            after = SimpleNamespace(id=HUMAN, guild=self.guild, roles=[])
            await self.client.on_member_update(self.user, after)
            self.client._safe_reconcile.assert_awaited_once()
            await asyncio.wait_for(self.client._relay_queue.join(), timeout=1)
            self.assertEqual(self.counts["send_cancelled_unknown"], 1)
            self.assertEqual(self.counts["send_accepted"], 0)
            self.target.send.assert_awaited_once()
            self.assertTrue(self.client._relay_queue.empty())
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    async def test_sdk_hang_hits_actual_send_deadline_without_claiming_failure_to_deliver(self):
        async def hold(*args, **kwargs):
            await asyncio.Event().wait()
        self.target.send.side_effect = hold
        with patch.object(self.adapter, "_SEND_TIMEOUT", .04):
            await asyncio.wait_for(self.deliver(), timeout=1)
        self.assertEqual(self.counts["send_attempt"], 1)
        self.assertEqual(self.counts["send_timeout_unknown"], 1)
        self.assertEqual(self.counts["send_accepted"], 0)
        self.target.send.assert_awaited_once()
        self.assertTrue(self.client._relay_queue.empty())

    async def test_final_continuity_change_is_not_sent(self):
        item = await self.next_item()
        original = self.client._roster_is_current
        visits = 0

        def roster(room):
            nonlocal visits
            accepted = original(room)
            visits += 1
            if visits == 2:
                # The speech producer reports a normal backlog overflow during
                # the final roster check, before the sender begins its API call.
                with self.client._intake_lock:
                    self.client._begin_loss_locked("overflow")
            return accepted

        with patch.object(self.client, "_roster_is_current", roster):
            await self.client._send_one_relay(item)
        self.target.send.assert_not_awaited()
        self.assertEqual(self.counts["send_attempt"], 0)
        self.assertEqual(self.counts["relay_overflow"], 1)
