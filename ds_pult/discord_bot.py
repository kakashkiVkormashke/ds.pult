"""Discord voice lifecycle and live, bounded PCM handoff (no audio files)."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Full, Queue
from threading import Lock

import discord
from discord.voice import VoiceClient

from .protocol import ProtocolError, encode_play, encode_playlist_next, encode_skip
from .recognizer import SpeechEngine

log = logging.getLogger(__name__)
_QUEUE_FRAMES = 64
_MAX_AUDIO_AGE = 0.30
_MAX_MEMBER_LOOKUPS = 4
_MEMBER_LOOKUP_TIMEOUT = 3.0
_ROLE_REFRESH_AFTER = 10.0
_ROLE_CHECK_MAX_AGE = 20.0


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
        if (
            self.generation != self.remote.generation
            or user_id not in self.remote.allowed_user_ids
        ):
            return
        pcm = data.pcm
        if not pcm or len(pcm) > 23040 or len(pcm) % 12:
            return
        try:
            self.remote._frames.put_nowait(
                (self.generation, user_id, time.monotonic(), pcm)
            )
        except Full:
            with self.remote._overflow_lock:
                self.remote._overflow = True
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
        self._overflow = False
        self._overflow_lock = Lock()
        self._reconcile_lock = asyncio.Lock()
        # Pycord owns Client._tasks for its scheduled gateway events.
        self._pult_tasks: list[asyncio.Task] = []
        self._pult_closing = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ds-pult-asr")
        self._worker_generation = -1
        self._identity_rejected = False
        self._gateway_available = True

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
                "inactive_pcm worker_generation_syncs worker_age_max_ms"
            )
            decision_fields = (
                "utterance_finalized too_short overlong other_speaker decode_calls decode_ended "
                "decode_errors decode_last_ms decode_max_ms empty_decode bad_word_metadata "
                "low_or_invalid_confidence wake_armed wake_mismatch no_match title_armed "
                "commands_produced commands_lost_overflow commands_lost_generation relay_offline "
                "relay_generation relay_overflow relay_voice relay_consent relay_input relay_preview"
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

    def _candidate_room(self):
        guild = self.get_guild(self.config.guild_id)
        if guild is None or guild.unavailable:
            return None
        for room in guild.voice_channels:
            if (
                isinstance(room, discord.VoiceChannel)
                and (self.config.follow_muzon or room.id in self.config.voice_channel_ids)
                and self.config.muzon_id in room.voice_states
            ):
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
        self.generation += 1
        self.allowed_user_ids = frozenset()
        self._room_id = None
        self._active_roster = frozenset()
        purged = 0
        while True:
            try:
                self._frames.get_nowait()
            except Empty:
                break
            purged += 1
        self._tally(invalidations=1, invalidation_purged_pcm=purged)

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
                asyncio.create_task(self._follow_loop(), name="ds-pult-follow"),
            ]
        await self._safe_reconcile()

    async def on_disconnect(self):
        # Voice transport can outlive the gateway; stop recognition immediately.
        self._gateway_available = False
        self._invalidate()

    async def on_resumed(self):
        if self._pult_closing or self.is_closed():
            return
        self._gateway_available = True
        await self._safe_reconcile()

    async def on_voice_state_update(self, member, before, after):
        if member.guild.id != self.config.guild_id:
            return
        before_id = getattr(before.channel, "id", None)
        after_id = getattr(after.channel, "id", None)
        remote = member.id == self.config.bot_id
        deafen_changed = remote and (before.deaf, before.self_deaf) != (
            after.deaf, after.self_deaf
        )
        expected_room = self._expected_room()
        touches_voice_room = (
            self._room_id is not None and self._room_id in {before_id, after_id}
        ) or (expected_room is not None and expected_room.id in {before_id, after_id})
        if deafen_changed or (before_id != after_id and (
            remote or member.id == self.config.muzon_id or (not member.bot and touches_voice_room)
        )):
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
            self._room_id = room.id
            self._active_roster = roster
            self.allowed_user_ids = users
            try:
                vc.start_recording(_LiveSink(self, self.generation))
                log.info("Voice diagnostic: receive callback registered.")
            except Exception as exc:
                log.warning("Voice diagnostic: receive setup failed (%s).", type(exc).__name__)
                self._invalidate()
                raise

    def _worker_stop(self, generation):
        # Same order as the original guard. Use its result for attribution; do not
        # resample state later to guess why frames/commands were rejected.
        if generation != self.generation:
            return "generation"
        if self._overflow:
            return "overflow"
        return None

    def _recognize(self, generation, frames, overflow):
        commands = []
        delta = Counter()
        oldest_age = None

        def abort(reason, remaining):
            delta[f"batch_{reason}_pcm"] += remaining
            delta[f"commands_lost_{reason}"] += len(commands)
            return []

        try:
            if self._worker_generation != generation or overflow:
                if self._worker_generation != generation:
                    delta["worker_generation_syncs"] += 1
                self.engine.reset()
                self._worker_generation = generation
            if overflow:
                return abort("overflow", len(frames))
            for i, (frame_generation, uid, seen_at, pcm) in enumerate(frames):
                if reason := self._worker_stop(generation):
                    self.engine.reset()
                    return abort(reason, len(frames) - i)
                if frame_generation != generation:
                    delta["wrong_generation_pcm"] += 1
                    continue
                age = time.monotonic() - seen_at
                oldest_age = age if oldest_age is None else max(oldest_age, age)
                if age > _MAX_AUDIO_AGE:
                    delta["stale_pcm"] += 1
                    self.engine.reset(uid)
                    continue
                # A feed *call*, not proof of audible speech or a decoder call.
                mono = _downsample(pcm)
                delta["fed_pcm"] += 1
                commands.extend(self.engine.feed(uid, mono, seen_at=seen_at))
            if reason := self._worker_stop(generation):
                self.engine.reset()
                return abort(reason, 0)
            commands.extend(self.engine.tick())
            if reason := self._worker_stop(generation):
                return abort(reason, 0)
            return commands
        finally:
            # One merge per active batch; no telemetry lock per PCM frame in the worker.
            if delta or commands:
                delta["commands_produced"] += len(commands)
                with self._voice_diag_lock:
                    self._pipeline_diag.update(delta)
                    if oldest_age is not None and 0 <= oldest_age < float("inf"):
                        self._pipeline_diag["worker_age_max_ms"] = max(
                            self._pipeline_diag["worker_age_max_ms"], int(oldest_age * 1000)
                        )

    async def _audio_pump(self):
        loop = asyncio.get_running_loop()
        while True:
            # Unknown users can enter the roster with no member update event.
            if self._room_id is not None:
                room = self._expected_room()
                if (room is None or room.id != self._room_id or not self._voice_is_live(room)
                        or not self._roster_is_current(room)):
                    self._invalidate()
            generation = self.generation
            frames = []
            for _ in range(32):
                try:
                    frames.append(self._frames.get_nowait())
                except Empty:
                    break
            with self._overflow_lock:
                overflow = self._overflow
                self._overflow = False
            if overflow:
                # A dropped interval is never spliced onto fresh speech.
                purged = len(frames)
                frames.clear()
                while True:
                    try:
                        self._frames.get_nowait()
                    except Empty:
                        break
                    purged += 1
                self._tally(overflow_flushes=1, overflow_purged_pcm=purged)
            if self._room_id is not None or self._worker_generation != generation:
                try:
                    commands = await loop.run_in_executor(
                        self._executor, self._recognize, generation, frames, overflow
                    )
                    for uid, action, query in commands:
                        await self._relay(uid, action, generation, query)
                except (discord.DiscordException, OSError, TimeoutError) as exc:
                    log.warning("Command relay failed (%s).", type(exc).__name__)
                except Exception as exc:
                    log.error("Recognition failed (%s); stopping to avoid unintended commands.", type(exc).__name__)
                    self._invalidate()
                    await self.close()
                    return
            elif frames:
                self._tally(inactive_pcm=len(frames))
            await asyncio.sleep(0.05)

    async def _relay(self, user_id, action, generation, query=None):
        if action not in {"skip", "play", "playlist_next"}:
            self._tally(relay_input=1)
            return
        if generation != self.generation:
            self._tally(relay_generation=1)
            return
        if not self.is_ready() or not self._gateway_available:
            self._tally(relay_offline=1)
            return
        if self._overflow:
            self._tally(relay_overflow=1)
            return
        room = self._expected_room()
        if room is None or room.id != self._room_id or not self._voice_is_live(room):
            self._tally(relay_voice=1)
            return
        if user_id not in self.allowed_user_ids or not self._roster_is_current(room):
            self._tally(relay_consent=1)
            return
        envelope = dict(guild_id=room.guild.id, voice_channel_id=room.id, user_id=user_id)
        try:
            if action == "play":
                content, _metadata = encode_play(**envelope, query=query)
            elif query is None:
                encode = encode_skip if action == "skip" else encode_playlist_next
                content, _metadata = encode(**envelope)
            else:
                self._tally(relay_input=1)
                return
        except ProtocolError:
            self._tally(relay_input=1)
            return
        self._tally(relay_preview=1)
        # This branch is a locked preview: there is intentionally no Discord
        # message send path, even if a caller mutates configuration at runtime.
        log.info("Preview: recognized %s; no Discord message sent.", action)
        if action == "play" and self.config.preview_print_track_title:
            log.info("Preview: recognized track title %r.", content)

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
    # Upstream handshake diagnostics can contain transient credentials.
    logging.getLogger("discord.voice").setLevel(logging.CRITICAL + 1)
    logging.getLogger("discord.gateway").setLevel(logging.CRITICAL + 1)
    if not config.dry_run:
        raise ValueError("This preview cannot send commands: keep DRY_RUN enabled")
    client = make_client(config, engine)
    client.run(config.token)
    if client._identity_rejected:
        raise RuntimeError("Discord token does not belong to configured remote bot")


