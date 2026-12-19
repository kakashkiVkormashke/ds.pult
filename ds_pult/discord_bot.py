"""Discord voice lifecycle and live, bounded PCM handoff (no audio files)."""
from __future__ import annotations

import asyncio
import logging
import math
import re
import time
import unicodedata
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Lock

import discord
from discord.voice import VoiceClient

from .config import MUZON_REQUEST_CHANNEL_ID, TRUSTED_PULT_BOT_ID
from .protocol import ProtocolError, RelayMessage, decode_relay, encode_play, encode_playlist_next, encode_skip
from .recognizer import BYTES_PER_SECOND, SILENCE_SECONDS, SpeechEngine

log = logging.getLogger(__name__)
_QUEUE_FRAMES = 64
_MAX_AUDIO_AGE = 0.30  # From sink receipt to intake only.
_STAGED_FRAMES = 128
_STAGED_WINDOWS = 64
_MAX_STAGED_WAIT = 1.5  # End-to-end processing budget from intake, including active work.
_MAX_EFFECT_AGE = 2.0  # From capture-side utterance finalization, not from inference.
_GATE_TIMEOUT = 0.25
_MAX_MEMBER_LOOKUPS = 4
_MEMBER_LOOKUP_TIMEOUT = 3.0
_ROLE_REFRESH_AFTER = 10.0
_ROLE_CHECK_MAX_AGE = 20.0


# This mirrors the referenced Muzon receiver's additional title restrictions.
# Reject rather than rewriting the user's title.
_RECEIVER_NON_TITLE = re.compile(r"[<>@#*`_\[\]{}|\\]|://|www\.|[\w-]+\.[\w-]{2,}", re.I)
_SEND_QUEUE_SIZE = 8
_SEND_TIMEOUT = 4.0


@dataclass(frozen=True, repr=False)
class _Delivery:
    seq: int
    action: str
    user_id: int
    guild_id: int
    room_id: int
    generation: int
    loss_epoch: int
    deadline: float
    wire: RelayMessage
    nonce: str


@dataclass(frozen=True)
class _Window:
    epoch: tuple[int, int]
    frames: tuple[tuple[int, float, bytes], ...]
    watermark: float | None
    admitted_at: float
    gap_at: float | None


def _downsample(pcm: bytes) -> bytes:
    """48 kHz stereo s16le to 16 kHz mono s16le with a six-sample box filter."""
    if len(pcm) % 12:
        return b""
    from array import array
    from sys import byteorder

    samples = array("h")
    samples.frombytes(pcm)
    if byteorder != "little":
        samples.byteswap()
    mono = array(
        "h",
        (
            (samples[i] + samples[i + 1] + samples[i + 2]
             + samples[i + 3] + samples[i + 4] + samples[i + 5]) // 6
            for i in range(0, len(samples), 6)
        ),
    )
    if byteorder != "little":
        mono.byteswap()
    return mono.tobytes()


class _MutedVoiceClient(VoiceClient):
    async def connect(self, *, reconnect: bool, timeout: float):
        await super().connect(reconnect=reconnect, timeout=timeout, self_deaf=False, self_mute=True)


class _LiveSink(discord.sinks.Sink):
    """Use only the official sink callback; never use the base recording buffer."""

    def __init__(self, client: VoiceRemote, generation: int):
        super().__init__()
        self.remote = client
        self.generation = generation

    def write(self, data, user):
        self.remote._count_voice_frame()
        # A genuine Discord Object can be populated from Pycord's
        # authenticated voice speaker mapping despite a cold member cache.
        if not isinstance(user, discord.Object) and getattr(user, "bot", None) is not False:
            return
        user_id = getattr(user, "id", None)
        with self.remote._intake_lock:
            if (self.generation != self.remote.generation
                    or user_id not in self.remote.allowed_user_ids):
                return
            pcm = data.pcm
            if not pcm or len(pcm) > 23040 or len(pcm) % 12:
                return
            try:
                self.remote._frames.put_nowait((self.generation, user_id, time.monotonic(), pcm))
            except Full:
                self.remote._begin_loss_locked("overflow")
                full = True
            else:
                full = False
        if full:
            self.remote._tally(full_pcm=1)
        else:
            self.remote._count_voice_frame(queued=True)

    def cleanup(self):
        self.finished = True


class VoiceRemote(discord.Client):
    def __init__(self, config, engine):
        intents = discord.Intents.none()
        intents.guilds = intents.voice_states = True
        super().__init__(
            intents=intents,
            member_cache_flags=discord.MemberCacheFlags.from_intents(intents),
            allowed_mentions=discord.AllowedMentions.none(),
        )
        self.config = config
        self.engine = engine
        self.generation = 0
        self.allowed_user_ids: frozenset[int] = frozenset()
        self._room_id: int | None = None
        self._active_roster: frozenset[int] = frozenset()
        self._roles: dict[int, bool] = {}
        self._role_identity: int | None = None
        self._role_checks: dict[int, tuple[bool, float]] = {}
        self._voice_diag_lock = Lock()
        self._voice_diag_callbacks = 0
        self._voice_diag_queued = 0
        self._pipeline_diag = Counter()
        self._voice_diag_last = None
        self._voice_diag_time = 0.0
        self._frames: Queue[tuple[int, int, float, bytes]] = Queue(_QUEUE_FRAMES)
        self._intake_lock = Lock()
        self._staged = deque()
        self._staged_pcm = 0
        self._work_ready = asyncio.Event()
        self._loss_epoch = 0
        self._loss_kind = "continuity"
        self._pending_loss = None
        self._gap_at = None
        self._worker_epoch = (-1, -1)
        self._recover_from = None
        self._reconcile_lock = asyncio.Lock()
        # Pycord owns Client._tasks for its scheduled gateway events.
        self._pult_tasks: list[asyncio.Task] = []
        self._pult_closing = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ds-pult-asr")
        self._worker_generation = -1
        self._identity_rejected = False
        self._gateway_available = True
        self._send_enabled = config.dry_run is False
        if self._send_enabled:
            config.validate_relay_mode()
        self._delivery_config = config
        self._relay_queue: asyncio.Queue[_Delivery] = asyncio.Queue(_SEND_QUEUE_SIZE)
        self._relay_seq = 0
        self._active_post = None
        self._active_item: _Delivery | None = None
        self._active_attempted = False
        self._delivery_loop = None

    def _count_voice_frame(self, *, queued=False):
        with self._voice_diag_lock:
            if queued:
                self._voice_diag_queued += 1
            else:
                self._voice_diag_callbacks += 1

    def _tally(self, **increments):
        # Keys are code constants; never interpolate speaker IDs, PCM or recognition output.
        with self._voice_diag_lock:
            self._pipeline_diag.update(increments)

    def _voice_diagnostic(self, state, *, visible_humans=0, allowed=0, unknown=0, roster_size=0):
        now = time.monotonic()
        summary = (state, visible_humans, allowed, unknown, roster_size)
        elapsed = now - self._voice_diag_time
        if self._voice_diag_last is None or elapsed >= 15 or (
            elapsed >= 2 and summary != self._voice_diag_last
        ):
            self._voice_diag_last = summary
            self._voice_diag_time = now
            with self._voice_diag_lock:
                callbacks, queued = self._voice_diag_callbacks, self._voice_diag_queued
                counts = self._pipeline_diag.copy()
            speech = self.engine.diagnostic_counts() if isinstance(self.engine, SpeechEngine) else {}
            # Only fixed field names and aggregate numbers ever reach these two summaries.
            transport_fields = (
                "fed_pcm stale_pcm full_pcm overflow_flushes overflow_purged_pcm batch_overflow_pcm "
                "invalidations invalidation_purged_pcm batch_generation_pcm wrong_generation_pcm "
                "inactive_pcm worker_generation_syncs worker_age_max_ms ingress_age_max_ms "
                "continuity_flushes continuity_purged_pcm batch_continuity_pcm "
                "invalid_intake_pcm recovery_drop_pcm"
            )
            decision_fields = (
                "utterance_finalized too_short overlong other_speaker decode_calls decode_ended "
                "decode_errors decode_last_ms decode_max_ms empty_decode bad_word_metadata "
                "low_or_invalid_confidence wake_armed wake_mismatch no_match title_armed "
                "commands_produced commands_lost_overflow commands_lost_generation relay_offline "
                "relay_generation relay_overflow relay_voice relay_consent relay_input relay_preview "
                "commands_lost_continuity relay_continuity relay_late decode_veto_before decode_veto_after"
            )
            def fields(keys, values):
                fixed = ((key, values.get(key, 0)) for key in keys.split())
                return " ".join(f"{key}={value}" for key, value in fixed if type(value) is int)

            log.info(
                "Voice diagnostic: state=%s roster=%d humans=%d unresolved=%d allowed=%d "
                "callbacks=%d queued_pcm=%d queue_now=%d %s",
                state, roster_size, visible_humans, unknown, allowed, callbacks, queued,
                self._frames.qsize(), fields(transport_fields, counts),
            )
            log.info("Recognition diagnostic: %s", fields(decision_fields, {**counts, **speech}))
            delivery_fields = (
                "relay_queued relay_queue_full send_target send_permissions send_receiver_format "
                "send_attempt send_accepted send_forbidden send_not_found send_rate_limited "
                "send_http_error send_timeout_unknown send_transport_unknown send_cancelled_unknown send_internal"
            )
            log.info("Delivery diagnostic: mode=%s queue_now=%d %s",
                     "live" if self._send_enabled else "preview", self._relay_queue.qsize(),
                     fields(delivery_fields, counts))

    def _live_follow_enabled(self):
        return self._send_enabled and self.config.follow_muzon is True

    def _voice_room_in_scope(self, room_id):
        listed = self.config.voice_channel_ids
        return room_id in listed or (
            self.config.follow_muzon is True and (not self._send_enabled or not listed)
        )

    def _candidate_room(self):
        guild = self.get_guild(self.config.guild_id)
        if guild is None or guild.unavailable:
            return None
        if self._live_follow_enabled():
            # Pinned Pycord stores one gateway state per user in each guild.
            # Read that state even with a cold member cache; never search
            # arbitrary rooms/clients or fall back to a previously used room.
            voice = guild._voice_state_for(self.config.muzon_id)
            room = getattr(voice, "channel", None)
            if (isinstance(room, discord.VoiceChannel) and room.guild is guild
                    and guild.id == self.config.guild_id and guild.get_channel(room.id) is room
                    and self._voice_room_in_scope(room.id)):
                return room
            return None
        for room in guild.voice_channels:
            if (isinstance(room, discord.VoiceChannel) and self._voice_room_in_scope(room.id)
                    and self.config.muzon_id in room.voice_states):
                return room
        return None

    def _bot_role(self, guild, user_id) -> bool | None:
        member = guild.get_member(user_id)
        cached = getattr(member, "bot", None)
        if isinstance(cached, bool):
            return cached
        if self.user is not None and self.user.id == user_id:
            return True
        return self._roles.get(user_id)

    def _expected_room(self):
        room = self._candidate_room()
        if room is not None and self._bot_role(room.guild, self.config.muzon_id) is True:
            return room
        return None

    def _consent_role(self, guild):
        name = self.config.consent_role_name
        if name is None:
            return None
        matches = [role for role in guild.roles if role.name == name]
        if len(matches) != 1 or matches[0].id == guild.id or matches[0].managed:
            return None
        role_id = matches[0].id
        if self._role_identity is None:
            self._role_identity = role_id
        return role_id if self._role_identity == role_id else None

    async def _resolve_roles(self, room, roster, role_id):
        # The bot flag can be reused. Role membership needs a fresh REST
        # member rather than Pycord's gateway cache.
        self._roles = {uid: bot for uid, bot in self._roles.items() if uid in roster}
        self._role_checks = {uid: check for uid, check in self._role_checks.items() if uid in roster}
        now = time.monotonic()
        missing = []
        for uid in roster:
            bot = self._bot_role(room.guild, uid)
            previous = self._role_checks.get(uid)
            if bot is None or (
                bot is False and role_id is not None
                and (previous is None or now - previous[1] >= _ROLE_REFRESH_AFTER)
            ):
                missing.append(uid)
        if not missing:
            return {}, {}, set()
        missing.sort(key=lambda uid: (
            uid != self.config.muzon_id, self._role_checks.get(uid, (False, 0.0))[1],
            uid not in self.config.opted_in_user_ids, uid,
        ))

        async def fetch(user_id):
            started = time.monotonic()
            try:
                member = await asyncio.wait_for(
                    room.guild.fetch_member(user_id), timeout=_MEMBER_LOOKUP_TIMEOUT,
                )
            except (discord.DiscordException, OSError, TimeoutError):
                return user_id, None, None
            bot = getattr(member, "bot", None)
            if getattr(member, "id", None) != user_id or not isinstance(bot, bool):
                return user_id, None, None
            consent = None
            if bot is False and role_id is not None:
                consent = (any(role.id == role_id for role in member.roles), started)
            return user_id, bot, consent

        roles, consents, failed = {}, {}, set()
        for uid, bot, consent in await asyncio.gather(
            *(fetch(uid) for uid in missing[:_MAX_MEMBER_LOOKUPS])
        ):
            if bot is None:
                failed.add(uid)
                continue
            roles[uid] = bot
            if consent is not None:
                consents[uid] = consent
        return roles, consents, failed

    def _voice_is_live(self, room) -> bool:
        vc = room.guild.voice_client
        if vc is None or not vc.is_connected() or getattr(vc.channel, "id", None) != room.id:
            return False
        voice = room.voice_states.get(self.config.bot_id)
        return bool(
            voice is not None and not voice.deaf and not voice.self_deaf
            and vc.is_dave_connection()
        )

    def _room_users(self, room, roster):
        ignored = self.config.ignored_bot_ids | {self.config.muzon_id, self.config.bot_id}
        roles = {uid: self._bot_role(room.guild, uid) for uid in roster}
        humans = frozenset(uid for uid, bot in roles.items() if bot is False)
        unknown = sum(bot is None for bot in roles.values())
        if unknown:
            return "waiting_member_identity", humans, frozenset(), unknown
        if self.config.consent_role_name is not None:
            if self._consent_role(room.guild) is None:
                return "waiting_consent_role", humans, frozenset(), 0
            now = time.monotonic()
            checks = [self._role_checks.get(uid) for uid in humans]
            if any(check is None or now - check[1] >= _ROLE_CHECK_MAX_AGE for check in checks):
                return "waiting_role_verification", humans, frozenset(), 0
            if not all(check[0] for check in checks):
                return "waiting_consent", humans, frozenset(), 0
        elif not humans <= self.config.opted_in_user_ids:
            return "waiting_consent", humans, frozenset(), 0
        users = humans - ignored
        return "eligible" if users else "no_eligible_room_members", humans, users, 0

    def _roster_is_current(self, room):
        roster = frozenset(room.voice_states)
        if roster != self._active_roster:
            return False
        return self._room_users(room, roster)[2] == self.allowed_user_ids

    def _invalidate(self):
        with self._intake_lock:
            self.generation += 1
            self.allowed_user_ids = frozenset()
            self._room_id = None
            self._active_roster = frozenset()
            self._pending_loss = None
            self._gap_at = None
            purged = self._clear_staging_locked()
            while True:
                try:
                    self._frames.get_nowait()
                except Empty:
                    break
                purged += 1
        # Event-loop-owned. A queued command must not survive a reconnect,
        # room change or observed consent change. An HTTP request already
        # submitted to Discord cannot be recalled or assumed not delivered.
        while not self._relay_queue.empty():
            item = self._relay_queue.get_nowait()
            self._delivery_event(item.seq, item.action, "relay_generation")
            self._relay_queue.task_done()
        if self._active_post is not None:
            self._active_post.cancel()
        self._tally(invalidations=1, invalidation_purged_pcm=purged)
        self._work_ready.set()

    async def on_ready(self):
        if self._pult_closing or self.is_closed():
            return
        if self.user is None or self.user.id != self.config.bot_id:
            log.error("Discord token does not belong to configured remote bot.")
            self._identity_rejected = True
            await self.close()
            return
        self._gateway_available = True
        if not self._pult_tasks:
            self._pult_tasks = [
                asyncio.create_task(self._audio_pump(), name="ds-pult-audio"),
                asyncio.create_task(self._recognition_loop(), name="ds-pult-recognition"),
                asyncio.create_task(self._follow_loop(), name="ds-pult-follow"),
            ]
            if self._send_enabled:
                self._pult_tasks.append(asyncio.create_task(self._send_loop(), name="ds-pult-delivery"))
        await self._safe_reconcile()

    async def on_error(self, event_method, *args, **kwargs):
        # Pycord's default handler prints the exception and input to stderr.
        # Neither an event payload nor its exception text is a safe diagnostic.
        log.error("Unhandled Discord event; closing the remote.")
        if not self._pult_closing:
            await self.close()

    async def on_disconnect(self):
        # Voice transport can outlive the gateway; stop recognition immediately.
        self._gateway_available = False
        self._invalidate()

    async def on_resumed(self):
        if self._pult_closing or self.is_closed():
            return
        self._gateway_available = True
        await self._safe_reconcile()

    def dispatch(self, event, *args, **kwargs):
        if self._live_follow_enabled() and not self._pult_closing:
            # Pycord mutates the gateway cache before dispatching and schedules
            # the async handler afterwards. Invalidate now: A -> B -> A cannot
            # restore the old scope before our coroutine gets its first turn.
            if event == "disconnect":
                self._gateway_available = False
                self._invalidate()
            elif event == "voice_state_update" and len(args) == 3:
                try:
                    invalidate = self._voice_breaks_continuity(*args)
                except Exception:
                    # Leave handling/reporting to the existing protected event
                    # coroutine; discard current work without logging payloads.
                    invalidate = True
                if invalidate:
                    self._invalidate()
            elif event in ("guild_unavailable", "guild_remove") and args:
                if getattr(args[0], "id", None) == self.config.guild_id:
                    self._invalidate()
        super().dispatch(event, *args, **kwargs)

    def _voice_breaks_continuity(self, member, before, after):
        if member.guild.id != self.config.guild_id:
            return False
        before_id = getattr(before.channel, "id", None)
        after_id = getattr(after.channel, "id", None)
        remote = member.id == self.config.bot_id
        if remote and (before.deaf, before.self_deaf) != (after.deaf, after.self_deaf):
            return True
        if before_id == after_id:
            return False
        if remote or member.id == self.config.muzon_id:
            return True
        if member.bot:
            return False
        expected_room = self._expected_room()
        return (
            self._room_id is not None and self._room_id in {before_id, after_id}
        ) or (expected_room is not None and expected_room.id in {before_id, after_id})

    async def on_voice_state_update(self, member, before, after):
        if self._voice_breaks_continuity(member, before, after):
            self._invalidate()
            await self._safe_reconcile()

    async def on_member_update(self, before, after):
        # Opportunistic without Members intent; REST expiry still applies.
        if self.config.consent_role_name is None or after.guild.id != self.config.guild_id:
            return
        role_id = self._consent_role(after.guild)
        if role_id is None:
            return
        had_role = any(role.id == role_id for role in before.roles)
        has_role = any(role.id == role_id for role in after.roles)
        if had_role != has_role:
            self._role_checks.pop(after.id, None)
            room = self._candidate_room()
            if room is not None and after.id in room.voice_states:
                self._invalidate()
                await self._safe_reconcile()

    async def _follow_loop(self):
        while True:
            await asyncio.sleep(4)
            if self.is_ready() and not self.is_closed():
                await self._safe_reconcile()

    async def _safe_reconcile(self):
        try:
            await self._reconcile()
        except (discord.DiscordException, OSError, TimeoutError) as exc:
            self._invalidate()
            log.warning("Voice reconciliation failed (%s); retrying.", type(exc).__name__)
        except Exception:
            log.error("Unexpected voice reconciliation failure; closing the remote.")
            await self.close()

    async def _reconcile(self):
        async with self._reconcile_lock:
            if self._pult_closing or self.is_closed() or not self.is_ready() or not self._gateway_available:
                return
            guild = self.get_guild(self.config.guild_id)
            vc = guild.voice_client if guild is not None else None
            room = self._candidate_room()
            if room is None:
                if vc is not None or self._room_id is not None:
                    self._invalidate()
                self._roles.clear()
                self._role_checks.clear()
                if vc is not None:
                    await vc.disconnect(force=True)
                return
            roster = frozenset(room.voice_states)
            if self._room_id is not None and not self._roster_is_current(room):
                self._invalidate()
            generation = self.generation
            role_id = self._consent_role(room.guild)
            resolved, consents, failed = await self._resolve_roles(room, roster, role_id)
            candidate = self._candidate_room()
            if (
                generation != self.generation or not self._gateway_available
                or candidate is None or candidate.id != room.id
                or candidate.guild.id != room.guild.id or frozenset(candidate.voice_states) != roster
                or self._consent_role(candidate.guild) != role_id
            ):
                return
            self._roles.update(resolved)
            for uid in failed:
                self._role_checks.pop(uid, None)
            self._role_checks.update(consents)
            if self._bot_role(room.guild, self.config.muzon_id) is not True:
                self._voice_diagnostic("waiting_muzon_identity")
                if vc is not None:
                    self._invalidate()
                    await vc.disconnect(force=True)
                return
            if vc is not None and (
                not vc.is_connected() or getattr(vc.channel, "id", None) != room.id
            ):
                self._invalidate()
                await vc.disconnect(force=True)
                vc = None
            if vc is None:
                if (self._pult_closing or self.is_closed() or not self.is_ready()
                        or not self._gateway_available or self._expected_room() != room):
                    return
                vc = await room.connect(cls=_MutedVoiceClient, timeout=12.0)
                # Our own Discord voice-state update can legitimately change
                # generation here. Check lifecycle and room, not that counter.
                if (self._pult_closing or self.is_closed() or not self.is_ready()
                        or not self._gateway_available or self._expected_room() != room):
                    await vc.disconnect(force=True)
                    return
            roster = frozenset(room.voice_states)
            live = self._voice_is_live(room)
            state, humans, users, unknown = self._room_users(room, roster)
            if not live:
                users = frozenset()
            if not vc.is_connected():
                state = "waiting_voice_transport"
            elif not vc.is_dave_connection():
                state = "waiting_dave"
            elif not live:
                state = "waiting_voice_state_or_undeafen"
            self._voice_diagnostic(
                state, visible_humans=len(humans), allowed=len(users),
                unknown=unknown, roster_size=len(roster),
            )
            if (self._room_id == room.id and roster == self._active_roster
                    and users == self.allowed_user_ids and vc.is_recording()):
                return

            self._invalidate()
            if vc.is_recording():
                vc.stop_recording()
            if not users:
                return
            with self._intake_lock:
                self._room_id = room.id
                self._active_roster = roster
                self.allowed_user_ids = users
                generation = self.generation
            try:
                vc.start_recording(_LiveSink(self, generation))
                log.info("Voice diagnostic: receive callback registered.")
            except Exception as exc:
                log.warning("Voice diagnostic: receive setup failed (%s).", type(exc).__name__)
                self._invalidate()
                raise

    def _active_capture(self):
        if (self._room_id is None or self._pult_closing or not self._gateway_available
                or not self.is_ready()):
            return False
        room = self._expected_room()
        return (room is not None and room.id == self._room_id and self._voice_is_live(room)
                and self._roster_is_current(room))

    def _clear_staging_locked(self):
        count = self._staged_pcm
        self._staged.clear()
        self._staged_pcm = 0
        return count

    def _begin_loss_locked(self, reason):
        if self._pending_loss is None:
            self._loss_epoch += 1
            self._loss_kind = self._pending_loss = reason
            # This method also runs on the sink/ASR thread. Don't call asyncio
            # APIs there apart from call_soon_threadsafe. Recheck the epoch
            # when the callback runs; a later clean command must survive.
            loop = self._delivery_loop
            if loop is not None:
                try:
                    loop.call_soon_threadsafe(self._cancel_loss_post, self.generation, self._loss_epoch)
                except RuntimeError:  # loop already closed
                    pass

    def _cancel_loss_post(self, generation, epoch):
        item = self._active_item
        if (item is not None and item.generation == generation and item.loss_epoch < epoch
                and self._active_post is not None):
            self._active_post.cancel()

    def _flush_loss_locked(self, now, ingress):
        reason = self._pending_loss
        staged = self._clear_staging_locked()
        self._gap_at = now
        self._pending_loss = None
        if reason == "overflow":
            return dict(overflow_flushes=1, overflow_purged_pcm=ingress + staged)
        return dict(continuity_flushes=1, continuity_purged_pcm=ingress + staged)

    def _admit_audio(self):
        """Own the input-time cutoff independently of any running ASR."""
        if self._room_id is not None and not self._active_capture():
            self._invalidate()
        delta = {}
        with self._intake_lock:
            # Sink stamps and puts under the same lock. Nothing still unseen
            # can enter later with a timestamp before this complete cut.
            now = time.monotonic()
            incoming = []
            while True:
                try:
                    incoming.append(self._frames.get_nowait())
                except Empty:
                    break
            if (self._staged and now - self._staged[0].admitted_at > _MAX_STAGED_WAIT):
                self._begin_loss_locked("continuity")
            if self._pending_loss is not None:
                delta = self._flush_loss_locked(now, len(incoming))
            elif self._room_id is None:
                if incoming:
                    delta["inactive_pcm"] = len(incoming)
            else:
                frames = []
                oldest = 0
                stale = invalid = old_generation = 0
                for gen, uid, seen_at, pcm in incoming:
                    if gen != self.generation:
                        old_generation += 1
                        continue
                    age = now - seen_at
                    if not math.isfinite(age) or age < 0:
                        invalid += 1
                    elif age > _MAX_AUDIO_AGE:
                        oldest = max(oldest, int(age * 1000))
                        stale += 1
                    else:
                        oldest = max(oldest, int(age * 1000))
                        frames.append((uid, seen_at, pcm))
                if stale or invalid:
                    # Even a quiet missing frame is a discontinuity. Never
                    # append the trailing portion of this intake window.
                    self._begin_loss_locked("continuity")
                    delta.update(self._flush_loss_locked(now, len(frames)))
                    delta["stale_pcm"] = stale
                    delta["invalid_intake_pcm"] = invalid
                elif (self._staged_pcm + len(frames) > _STAGED_FRAMES
                        or len(self._staged) >= _STAGED_WINDOWS):
                    self._begin_loss_locked("continuity")
                    delta.update(self._flush_loss_locked(now, len(frames)))
                else:
                    epoch = (self.generation, self._loss_epoch)
                    self._staged.append(_Window(epoch, tuple(frames), now, now, self._gap_at))
                    self._staged_pcm += len(frames)
                if old_generation:
                    delta["wrong_generation_pcm"] = old_generation
                if oldest:
                    with self._voice_diag_lock:
                        self._pipeline_diag["ingress_age_max_ms"] = max(
                            self._pipeline_diag["ingress_age_max_ms"], oldest)
        if delta:
            self._tally(**delta)
        self._work_ready.set()

    def _take_work(self):
        with self._intake_lock:
            if self._pending_loss is not None:
                return None
            if self._staged:
                work = self._staged.popleft()
                self._staged_pcm -= len(work.frames)
                return work
            epoch = (self.generation, self._loss_epoch)
            if self._worker_epoch != epoch:
                return _Window(epoch, (), None, time.monotonic(), self._gap_at)
        return None

    def _worker_stop(self, work):
        with self._intake_lock:
            if work.epoch[0] != self.generation:
                return "generation"
            if work.epoch[1] != self._loss_epoch:
                return self._loss_kind
            if time.monotonic() - work.admitted_at > _MAX_STAGED_WAIT:
                self._begin_loss_locked("continuity")
                return "continuity"
        return None

    def _reject_late_work(self, work):
        with self._intake_lock:
            if work.epoch == (self.generation, self._loss_epoch):
                self._begin_loss_locked("continuity")

    def _decode_permitted(self, work, user_id, finalized_at, loop):
        """Revalidate Discord-owned state on its loop, not from the ASR thread."""
        deadline = finalized_at + _MAX_EFFECT_AGE
        if self._worker_stop(work):
            return False
        if time.monotonic() > deadline:
            self._reject_late_work(work)
            return False
        answer = Future()

        def validate():
            if not answer.set_running_or_notify_cancel():
                return
            try:
                capture = self._active_capture()
                if not capture and self._room_id is not None:
                    self._invalidate()
                answer.set_result(capture and user_id in self.allowed_user_ids
                                  and self._worker_stop(work) is None)
            except Exception as exc:
                answer.set_exception(exc)

        try:
            loop.call_soon_threadsafe(validate)
        except RuntimeError:  # loop already closed
            self._reject_late_work(work)
            return False
        try:
            permitted = answer.result(timeout=_GATE_TIMEOUT)
        except TimeoutError:
            answer.cancel()
            self._reject_late_work(work)
            return False
        if time.monotonic() > deadline:
            self._reject_late_work(work)
            return False
        # The final epoch check linearizes ASR admission with an observed loss
        # or revocation; an already admitted native call cannot be interrupted.
        return permitted and self._worker_stop(work) is None

    def _recognize(self, work, loop):
        # Only the single executor owns engine state and the recovery boundary.
        commands = []
        delta = Counter()
        oldest_age = 0
        deadline = math.inf

        def permit(uid, finalized_at):
            nonlocal deadline
            if not self._decode_permitted(work, uid, finalized_at, loop):
                return False
            deadline = min(deadline, finalized_at + _MAX_EFFECT_AGE)
            return True

        def abort(reason, remaining):
            delta[f"batch_{reason}_pcm"] += remaining
            delta[f"commands_lost_{reason}"] += len(commands)
            self.engine.reset()
            return [], deadline

        try:
            if reason := self._worker_stop(work):
                return abort(reason, len(work.frames))
            if self._worker_epoch != work.epoch:
                if self._worker_generation != work.epoch[0]:
                    delta["worker_generation_syncs"] += 1
                self.engine.reset()
                self._worker_epoch = work.epoch
                self._worker_generation = work.epoch[0]
                self._recover_from = work.gap_at
            for i, (uid, seen_at, pcm) in enumerate(work.frames):
                if reason := self._worker_stop(work):
                    return abort(reason, len(work.frames) - i)
                oldest_age = max(oldest_age, int(1000 * (time.monotonic() - seen_at)))
                mono = _downsample(pcm)
                if self._recover_from is not None:
                    # Discard continuous speech following known loss; after a
                    # full captured quiet interval the next voice is a new phrase.
                    packet_start = seen_at - len(mono) / BYTES_PER_SECOND
                    if packet_start - self._recover_from < SILENCE_SECONDS:
                        if self.engine.is_loud(mono):
                            self._recover_from = seen_at
                        delta["recovery_drop_pcm"] += 1
                        continue
                    self._recover_from = None
                delta["fed_pcm"] += 1
                commands.extend(self.engine.feed(uid, mono, seen_at=seen_at, decode_guard=permit))
            if reason := self._worker_stop(work):
                return abort(reason, 0)
            if work.watermark is not None and self._recover_from is None:
                # The cutoff belongs to this complete ingress window, not to
                # ASR completion or newer PCM still waiting in the FIFO.
                commands.extend(self.engine.tick(seen_at=work.watermark, decode_guard=permit))
            if reason := self._worker_stop(work):
                return abort(reason, 0)
            return commands, deadline
        finally:
            if delta or commands:
                delta["commands_produced"] += len(commands)
                with self._voice_diag_lock:
                    self._pipeline_diag.update(delta)
                    if oldest_age:
                        self._pipeline_diag["worker_age_max_ms"] = max(
                            self._pipeline_diag["worker_age_max_ms"], oldest_age)

    async def _audio_pump(self):
        try:
            while True:
                self._admit_audio()
                await asyncio.sleep(0.05)
        except Exception as exc:
            log.error("Audio intake failed (%s); closing.", type(exc).__name__)
            await self.close()

    async def _recognition_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            work = self._take_work()
            if work is None:
                self._work_ready.clear()
                await self._work_ready.wait()
                continue
            try:
                commands, deadline = await loop.run_in_executor(self._executor, self._recognize, work, loop)
            except Exception as exc:
                log.error("Recognition failed (%s); stopping to avoid unintended commands.", type(exc).__name__)
                await self.close()
                return
            try:
                for uid, action, query in commands:
                    await self._relay(uid, action, work.epoch[0], query,
                                      loss_epoch=work.epoch[1], deadline=deadline)
            except (discord.DiscordException, OSError, TimeoutError) as exc:
                log.warning("Command relay failed (%s).", type(exc).__name__)
            except Exception as exc:
                log.error("Command gate failed (%s); closing.", type(exc).__name__)
                await self.close()
                return

    def _delivery_event(self, seq, action, stage):
        self._tally(**{stage: 1})
        # Process-local sequence, closed action/stage enums only. No human,
        # channel or message ID, nonce, title, transcript, or exception text.
        if seq is not None:
            log.info("Relay diagnostic: seq=%d action=%s stage=%s", seq, action, stage)

    def _delivery_gate(self, user_id, generation, loss_epoch, deadline):
        if generation != self.generation:
            return "relay_generation", None
        if self._pult_closing or not self.is_ready() or not self._gateway_available:
            return "relay_offline", None
        with self._intake_lock:
            if self._pending_loss is not None or (
                    loss_epoch is not None and loss_epoch != self._loss_epoch):
                return ("relay_overflow" if self._loss_kind == "overflow" else "relay_continuity"), None
        room = self._expected_room()
        if room is None or room.id != self._room_id or not self._voice_is_live(room):
            return "relay_voice", None
        if user_id not in self.allowed_user_ids or not self._roster_is_current(room):
            return "relay_consent", None
        if not time.monotonic() < deadline:
            return "relay_late", None
        return None, room

    async def _relay(self, user_id, action, generation, query=None, *, loss_epoch=None, deadline=math.inf):
        if action not in {"skip", "playlist_next", "play"}:
            self._tally(relay_input=1)
            return
        seq = None
        if self._send_enabled:
            self._relay_seq += 1
            seq = self._relay_seq
            log.info("Relay diagnostic: seq=%d action=%s stage=recognized", seq, action)
        with self._intake_lock:
            epoch = self._loss_epoch if loss_epoch is None else loss_epoch
        reason, room = self._delivery_gate(user_id, generation, epoch, deadline)
        if reason is not None:
            self._delivery_event(seq, action, reason)
            return
        envelope = dict(guild_id=room.guild.id, voice_channel_id=room.id, user_id=user_id)
        try:
            if action == "play":
                wire = encode_play(**envelope, query=query)
            elif query is None:
                encode = encode_skip if action == "skip" else encode_playlist_next
                wire = encode(**envelope)
            else:
                raise ProtocolError("Invalid control input")
        except ProtocolError:
            self._delivery_event(seq, action, "relay_input")
            return
        # A concurrent sink/worker loss may have arrived during validation.
        reason, _ = self._delivery_gate(user_id, generation, epoch, deadline)
        if reason is not None:
            self._delivery_event(seq, action, reason)
            return
        if not self._send_enabled:
            self._tally(relay_preview=1)
            log.info("Preview: recognized %s; no Discord message sent.", action)
            return
        if action == "play" and (_RECEIVER_NON_TITLE.search(wire.content) or
                                 any(unicodedata.category(c).startswith("C") for c in wire.content)):
            self._delivery_event(seq, action, "send_receiver_format")
            return
        if not self._voice_room_in_scope(room.id):
            self._delivery_event(seq, action, "relay_voice")
            return
        # Use the same 24-char nonce in the footer and platform create-message
        # idempotency option, including for any retries internal to Pycord.
        try:
            nonce = decode_relay(*wire).nonce
        except ProtocolError:  # e.g. a system clock jump since the envelope was created
            self._delivery_event(seq, action, "relay_input")
            return
        item = _Delivery(seq, action, user_id, room.guild.id, room.id, generation, epoch,
                         min(deadline, time.monotonic() + _MAX_EFFECT_AGE), wire, nonce)
        try:
            self._relay_queue.put_nowait(item)
        except asyncio.QueueFull:
            self._delivery_event(seq, action, "relay_queue_full")
        else:
            self._delivery_event(seq, action, "relay_queued")

    async def _send_one_relay(self, item):
        # A separate, single worker handles Discord I/O. It cannot stall PCM
        # intake or recognition and never re-enqueues an ambiguous result.
        self._delivery_loop = asyncio.get_running_loop()
        self._active_item, self._active_attempted = item, False
        self._active_post = asyncio.create_task(self._post_if_current(item))
        try:
            await self._active_post
        except asyncio.CancelledError:
            if self._active_attempted:
                stage = "send_cancelled_unknown"
            else:
                stage, _ = self._delivery_gate(item.user_id, item.generation, item.loss_epoch, item.deadline)
                stage = stage or "relay_offline"
            self._delivery_event(item.seq, item.action, stage)
            if asyncio.current_task().cancelling():
                raise
        except discord.Forbidden:
            self._delivery_event(item.seq, item.action, "send_forbidden")
        except discord.NotFound:
            self._delivery_event(item.seq, item.action, "send_not_found")
        except discord.HTTPException as exc:
            stage = ("send_transport_unknown" if exc.status >= 500 else
                     "send_rate_limited" if exc.status == 429 else "send_http_error")
            self._delivery_event(item.seq, item.action, stage)
        except TimeoutError:
            self._delivery_event(item.seq, item.action, "send_timeout_unknown")
        except (discord.DiscordException, OSError):
            self._delivery_event(item.seq, item.action, "send_transport_unknown")
        except Exception:
            self._delivery_event(item.seq, item.action,
                                 "send_transport_unknown" if self._active_attempted else "send_internal")
        finally:
            self._active_post = self._active_item = None
            self._active_attempted = False

    async def _post_if_current(self, item):
        def event(stage):
            self._delivery_event(item.seq, item.action, stage)
        reason, room = self._delivery_gate(item.user_id, item.generation, item.loss_epoch, item.deadline)
        if reason is not None:
            event(reason)
            return
        config = self.config
        if (not self._send_enabled or config is not self._delivery_config or config.dry_run
                or config.bot_id != TRUSTED_PULT_BOT_ID or getattr(self.user, "id", None) != config.bot_id
                or config.request_channel_id != MUZON_REQUEST_CHANNEL_ID or room.guild.id != config.guild_id
                or room.guild.id != item.guild_id or room.id != item.room_id
                or not self._voice_room_in_scope(room.id)):
            event("send_target")
            return
        target = room.guild.get_channel(config.request_channel_id)
        if (not isinstance(target, discord.TextChannel) or target.type != discord.ChannelType.text
                or target.id != MUZON_REQUEST_CHANNEL_ID or target.guild.id != config.guild_id):
            event("send_target")
            return
        me = room.guild.me
        if me is None or me.id != config.bot_id:
            event("send_permissions")
            return
        perm = target.permissions_for(me)
        if not (perm.view_channel and perm.send_messages and perm.embed_links):
            event("send_permissions")
            return
        embed = discord.Embed().set_footer(text=item.wire.metadata)
        # Recheck at the actual side effect, not just at queue admission.
        reason, _ = self._delivery_gate(item.user_id, item.generation, item.loss_epoch, item.deadline)
        if reason is not None:
            event(reason)
            return
        # Mark admission under the same lock the sink/ASR uses to publish
        # discontinuity. A later loss can cancel an admitted API request,
        # but cannot guarantee Discord has not already accepted it.
        with self._intake_lock:
            remaining = item.deadline - time.monotonic()
            if self.generation != item.generation:
                reason = "relay_generation"
            elif self._pending_loss is not None or self._loss_epoch != item.loss_epoch:
                reason = "relay_overflow" if self._loss_kind == "overflow" else "relay_continuity"
            elif not remaining > 0:
                reason = "relay_late"
            else:
                self._active_attempted = True
        if reason is not None:
            event(reason)
            return
        # Return from send only confirms the Discord Create Message API,
        # not downstream parsing, playback, or delivery of an acknowledgement.
        async with asyncio.timeout(min(_SEND_TIMEOUT, remaining)):
            event("send_attempt")
            await target.send(item.wire.content, embed=embed, allowed_mentions=discord.AllowedMentions.none(),
                              nonce=item.nonce, enforce_nonce=True)
        event("send_accepted")

    async def _send_loop(self):
        while True:
            item = await self._relay_queue.get()
            try:
                await self._send_one_relay(item)
            finally:
                self._relay_queue.task_done()
                del item  # don't retain the previous title while waiting for the next command

    async def close(self):
        self._pult_closing = True
        self._gateway_available = False
        self._invalidate()
        me = asyncio.current_task()
        for task in self._pult_tasks:
            if task is not me:
                task.cancel()
        await asyncio.gather(*(task for task in self._pult_tasks if task is not me), return_exceptions=True)
        try:
            await super().close()
        finally:
            self._executor.shutdown(wait=False, cancel_futures=True)


def make_client(config, engine):
    return VoiceRemote(config, engine)


def run(config, engine):
    # Upstream raw gateway/HTTP logs may include credential-bearing frames,
    # message bodies and footer IDs. Use only our own numeric diagnostics.
    sdk = logging.getLogger("discord")
    sdk.propagate = False
    if not any(isinstance(handler, logging.NullHandler) for handler in sdk.handlers):
        sdk.addHandler(logging.NullHandler())
    for name in ("discord", "discord.client", "discord.voice", "discord.voice.gateway",
                 "discord.gateway", "discord.http", "discord.opus"):
        logging.getLogger(name).setLevel(logging.CRITICAL + 1)
    config.validate_relay_mode()
    log.info("Pult startup: mode=%s", "preview" if config.dry_run else "live")
    client = make_client(config, engine)
    client.run(config.token)
    if client._identity_rejected:
        raise RuntimeError("Discord token does not belong to configured remote bot")


