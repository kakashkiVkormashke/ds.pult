"""Synthetic-only queue/timing/consent regressions; no media input or live Discord."""
from __future__ import annotations

import asyncio
import struct
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import test_integration as integration

from ds_pult import discord_bot as bot
from ds_pult.recognizer import SpeechEngine

S = SimpleNamespace
WAKE, FIRST, END, INLINE = 1001, 1201, 1401, 1801


def reply(text):
    return {"text": text, "result": [{"word": word, "conf": .99} for word in text.split()]}


def stereo(tag):
    return S(pcm=struct.pack("<h", tag) * 1920)


def mono(tag):
    return struct.pack("<h", tag) * 2100


def tags(pcm):
    return {sample for sample, in struct.iter_unpack("<h", pcm) if sample}


class StagedTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        guard = patch("socket.socket.connect", side_effect=AssertionError("network not allowed"))
        guard.start()
        self.addCleanup(guard.stop)
        await integration.DiscordVoiceRelayTests.asyncSetUp(self)
        self.muzon.voice = S(channel=self.room)
        self.guild.me.guild = self.guild
        self.user.guild = self.guild
        self.guest.guild = self.guild
        self.ms = 100_000
        self.calls = []
        self.ready = asyncio.Event()
        self.release = threading.Event()
        self.preview = asyncio.Event()
        self.completed = asyncio.Queue()
        self.loop = asyncio.get_running_loop()
        manual_time = patch.object(bot, "time", S(monotonic=self.clock))
        manual_time.start()
        self.addCleanup(manual_time.stop)
        self.addCleanup(self.release.set)

    def clock(self):
        return self.ms / 1000

    async def start(self, decode, *, roles=False):
        if roles:
            self.role = S(id=70, name="fixture_role", managed=False)
            self.guild.roles = [self.role]
            self.user.roles = self.other.roles = [self.role]
            self.remote.config = replace(self.config, consent_role_name="fixture_role")
        self.remote.engine = SpeechEngine("", wake_phrase="чупеп", decoder=decode, _clock=self.clock)
        await self.remote._reconcile()
        orig = self.remote._recognize

        def traced(work, loop):
            outcome = orig(work, loop)
            loop.call_soon_threadsafe(self.completed.put_nowait, work.watermark)
            return outcome

        self.remote._recognize = traced
        original_relay = self.remote._relay

        async def watch(*args, **kwargs):
            before = self.remote._pipeline_diag["relay_preview"]
            await original_relay(*args, **kwargs)
            if self.remote._pipeline_diag["relay_preview"] > before:
                self.preview.set()

        self.remote._relay = watch
        worker = asyncio.create_task(self.remote._recognition_loop())
        self.remote._pult_tasks = [worker]

    def native_wait(self):
        self.loop.call_soon_threadsafe(self.ready.set)
        if not self.release.wait(timeout=3):
            raise AssertionError("test native barrier timed out")

    @property
    def sink(self):
        return self.guild.voice_client.sink

    def now(self, rel):
        self.ms = 100_000 + rel

    async def wait_until(self, timestamp):
        async with asyncio.timeout(3):
            while await self.completed.get() != timestamp:
                pass
        await asyncio.sleep(0)

    async def window(self, at, tag=None, *, person=None, wait=True, count=1):
        self.now(at)
        if tag is not None:
            person = person or self.user
            for _ in range(count):
                self.sink.write(stereo(tag), person)
        stamp = self.clock()
        self.remote._admit_audio()
        if wait:
            await self.wait_until(stamp)

    async def prime(self, marker, *, two=False):
        for at in range(0, 181, 20):
            await self.window(at, marker)
            if two:
                await self.window(at + 1, marker, person=self.other)
        await self.window(650, wait=False)
        await asyncio.wait_for(self.ready.wait(), 2)

    async def test_delayed_asr_preserves_quiet_prefix_and_ordered_followup(self):
        def decode(pcm, armed):
            group = tags(pcm)
            self.calls.append((group, armed))
            if group == {WAKE}:
                self.native_wait()
                return reply("чупеп")
            if group == {FIRST, END} and armed:
                return reply("скип")
            return reply("")
        await self.start(decode)
        await self.prime(WAKE)
        # 56 complete ingress windows land while ASR holds the worker,
        # including a quiet packet waiting >1.1s after timely admission.
        for at in range(660, 1770, 20):
            tag = 0 if at < 820 or at > 1140 else FIRST if at < 970 else END
            await self.window(at, tag, wait=False)
        self.assertEqual(self.remote._staged_pcm, 56)
        self.now(1782)  # 1132 ms of synchronous native inference.
        self.release.set()
        await asyncio.wait_for(self.preview.wait(), 3)
        await self.wait_until(101.76)
        stat = self.remote._pipeline_diag
        self.assertEqual(stat["relay_preview"], 1)
        self.assertEqual(stat["fed_pcm"], self.remote._voice_diag_queued)
        self.assertEqual(stat["stale_pcm"], 0)
        self.assertEqual(stat["full_pcm"], 0)
        self.assertGreaterEqual(stat["worker_age_max_ms"], 1100)
        self.assertEqual(self.calls, [({WAKE}, False), ({FIRST, END}, True)])
        self.text.send.assert_not_awaited()

    async def test_real_quiet_intake_loss_disarms_and_quarantines_continuous_tail(self):
        # If fed, this fake decoder treats the continuous suffix as a valid
        # inline command. Guarding only against cross-gap concatenation is not
        # enough: the untrusted new suffix must never reach ASR in this test.
        def decode(pcm, armed):
            group = tags(pcm)
            self.calls.append(group)
            if group == {WAKE}:
                self.native_wait()
                return reply("чупеп")
            return reply("чупеп скип")
        await self.start(decode)
        await self.prime(WAKE)
        gen, loss = self.remote.generation, self.remote._loss_epoch
        self.now(660)
        self.sink.write(stereo(0), self.user)  # A genuinely unadmitted quiet frame.
        await self.window(981, wait=False)
        self.assertEqual(self.remote._pipeline_diag["stale_pcm"], 1)
        self.assertGreater(self.remote._loss_epoch, loss)
        self.assertEqual(self.remote.generation, gen)
        self.release.set()
        for at in range(1000, 1561, 20):
            await self.window(at, INLINE)
        await self.window(1900, 0)
        self.assertEqual(self.calls, [{WAKE}])
        self.assertFalse(self.preview.is_set())
        self.assertEqual(self.remote._pipeline_diag["recovery_drop_pcm"], 30)
        for at in range(2050, 2231, 20):
            await self.window(at, INLINE)
        await self.window(2710)
        await asyncio.wait_for(self.preview.wait(), 2)
        self.assertEqual(self.calls, [{WAKE}, {INLINE}])
        self.assertEqual(self.remote.engine.diagnostic_counts()["decode_veto_after"], 1)
        self.text.send.assert_not_awaited()

    async def test_revoke_regrant_while_a_running_never_starts_due_b(self):
        def decode(pcm, armed):
            self.calls.append(1)
            if len(self.calls) == 1:
                self.native_wait()
                return reply("")  # Original code still proceeded to due B.
            return reply("чупеп скип")
        await self.start(decode, roles=True)
        await self.prime(INLINE, two=True)
        captured_gen = self.remote.generation
        self.user.roles = []
        await self.remote.on_member_update(
            S(roles=[self.role]), S(id=self.user.id, guild=self.guild, roles=[]))
        self.assertFalse(self.remote.allowed_user_ids)
        self.user.roles = [self.role]
        await self.remote.on_member_update(
            S(roles=[]), S(id=self.user.id, guild=self.guild, roles=[self.role]))
        self.assertGreater(self.remote.generation, captured_gen)
        self.assertIn(self.user.id, self.remote.allowed_user_ids)
        self.release.set()
        await self.window(850)
        self.assertEqual(self.calls, [1])
        self.assertFalse(self.preview.is_set())
        self.assertEqual(self.remote.engine.diagnostic_counts()["decode_veto_after"], 1)
        self.text.send.assert_not_awaited()

    async def test_roster_rechecked_after_native_return_without_input_poll(self):
        def decode(pcm, armed):
            self.calls.append(1)
            self.native_wait()
            return reply("чупеп скип")
        await self.start(decode)
        await self.prime(INLINE)
        self.cached.pop(self.guest.id)
        self.room.voice_only[self.guest.id] = S(channel=self.room)
        self.release.set()
        # Do not call _admit_audio to flag the new roster; post-decode handoff
        # independently checks it using the Discord event loop.
        await self.wait_until(100.65)
        self.assertFalse(self.remote.allowed_user_ids)
        self.assertFalse(self.preview.is_set())
        self.assertEqual(self.calls, [1])
        self.text.send.assert_not_awaited()

    async def test_full_ingress_keeps_loss_after_flush_and_vetoes_completed_skip(self):
        def decode(pcm, armed):
            self.calls.append(1)
            self.native_wait()
            return reply("чупеп скип")
        await self.start(decode)
        await self.prime(INLINE)
        captured_loss = self.remote._loss_epoch
        await self.window(700, 0, wait=False, count=bot._QUEUE_FRAMES + 1)
        self.assertIsNone(self.remote._pending_loss)
        self.assertEqual(self.remote._pipeline_diag["full_pcm"], 1)
        self.assertEqual(self.remote._pipeline_diag["overflow_purged_pcm"], bot._QUEUE_FRAMES)
        self.assertGreater(self.remote._loss_epoch, captured_loss)
        self.release.set()
        await self.window(740)
        self.assertEqual(self.calls, [1])
        self.assertFalse(self.preview.is_set())
        self.assertEqual(self.remote.engine.diagnostic_counts()["decode_veto_after"], 1)

    async def test_staged_capacity_independent_of_ingress(self):
        def decode(pcm, armed):
            self.calls.append(1)
            self.native_wait()
            return reply("чупеп скип")
        await self.start(decode)
        await self.prime(INLINE)
        for at in (680, 700):
            await self.window(at, 0, wait=False, count=bot._QUEUE_FRAMES)
        self.assertEqual(self.remote._staged_pcm, bot._STAGED_FRAMES)
        self.assertTrue(self.remote._frames.empty())
        await self.window(720, 0, wait=False, count=1)
        self.assertEqual(self.remote._staged_pcm, 0)
        self.assertEqual(self.remote._pipeline_diag["continuity_purged_pcm"], 129)
        self.assertEqual(self.remote._pipeline_diag["full_pcm"], 0)
        self.release.set()
        await self.window(740)
        self.assertEqual(self.calls, [1])
        self.assertFalse(self.preview.is_set())

    async def test_late_effect_not_applied_even_without_loss_or_generation_change(self):
        # The relay guard is independent of 300ms admission and the wake window.
        await self.start(lambda pcm, armed: reply(""))
        self.now(2500)
        gen = self.remote.generation
        loss = self.remote._loss_epoch
        await self.remote._relay(self.user.id, "skip", gen,
                                 loss_epoch=loss, deadline=102.0)
        self.assertEqual(self.remote._pipeline_diag["relay_late"], 1)
        self.assertEqual(self.remote._pipeline_diag["relay_preview"], 0)
        self.assertEqual((self.remote.generation, self.remote._loss_epoch), (gen, loss))

    async def test_staging_wait_budget_vetoes_a_native_overrun_without_new_frames(self):
        def decode(pcm, armed):
            self.native_wait()
            return reply("чупеп скип")
        await self.start(decode)
        await self.prime(INLINE)
        self.now(2220)
        self.release.set()
        await self.wait_until(100.65)
        self.assertEqual(self.remote.engine.diagnostic_counts()["decode_veto_after"], 1)
        self.assertFalse(self.preview.is_set())

    async def test_old_sink_and_unconsented_source_do_not_read_pcm(self):
        class MustNotRead:
            @property
            def pcm(self):
                raise AssertionError("PCM on unconsented/stale source must not be read")

        await self.start(lambda pcm, armed: reply(""))
        saved = self.sink
        saved.write(MustNotRead(), self.guest)
        self.remote._invalidate()
        saved.write(MustNotRead(), self.user)
        self.assertEqual(self.remote._voice_diag_callbacks, 2)
        self.assertEqual(self.remote._voice_diag_queued, 0)

    async def test_closed_event_loop_fails_permission_closed_without_starting_native_work(self):
        await self.start(lambda pcm, armed: reply(""))
        at = self.clock()
        wave = bot._Window((self.remote.generation, self.remote._loss_epoch), (), at, at, None)
        closed_loop = asyncio.new_event_loop()
        closed_loop.close()
        self.assertFalse(self.remote._decode_permitted(wave, self.user.id, at, closed_loop))
        self.assertGreater(self.remote._loss_epoch, wave.epoch[1])
        self.assertFalse(self.preview.is_set())

    async def asyncTearDown(self):
        self.release.set()


def test_four_second_window_is_capture_clock_not_asr_completion():
    ms = [100_000]
    calls = []
    def decode(pcm, armed):
        calls.append(armed)
        if len(calls) == 1:
            ms[0] += 1132
            return reply("чупеп")
        return reply("скип")
    engine = SpeechEngine("", wake_phrase="чупеп", decoder=decode, _clock=lambda: ms[0]/1000)
    assert engine.feed(1, mono(WAKE), seen_at=100.0) == []
    ms[0] = 100_650
    assert engine.tick(seen_at=100.65) == []
    # Last-loud + 450ms + four seconds is 104.45, independent of the decode end.
    assert engine._armed.start_deadline == 104.45
    ms[0] = 104_500
    assert engine.feed(1, mono(FIRST)) == []
    ms[0] += 500
    assert engine.tick() == []
    assert calls == [False, False]
