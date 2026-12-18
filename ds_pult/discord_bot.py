"""Discord voice lifecycle and live, bounded PCM handoff (no audio files)."""
from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Full, Queue
from threading import Lock

import discord
from discord.voice import VoiceClient

from .protocol import ProtocolError, encode_play, encode_playlist_next, encode_skip

log = logging.getLogger(__name__)
_QUEUE_FRAMES = 64
_MAX_AUDIO_AGE = 0.30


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
        # If the identity has not been resolved to a Discord member, drop it.
        if user is None or getattr(user, "bot", True):
            return
        user_id = user.id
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
            # Failing closed avoids piecing together unrelated snippets.
            with self.remote._overflow_lock:
                self.remote._overflow = True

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
        self._frames: Queue[tuple[int, int, float, bytes]] = Queue(_QUEUE_FRAMES)
        self._overflow = False
        self._overflow_lock = Lock()
        self._reconcile_lock = asyncio.Lock()
        self._pult_tasks: list[asyncio.Task] = []
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ds-pult-asr")
        self._worker_generation = -1
        self._identity_rejected = False
        self._gateway_available = True

    def _expected_room(self):
        guild = self.get_guild(self.config.guild_id)
        if guild is None or guild.unavailable:
            return None
        muzon = guild.get_member(self.config.muzon_id)
        voice = muzon.voice if muzon is not None and muzon.bot else None
        room = voice.channel if voice else None
        if (
            isinstance(room, discord.VoiceChannel)
            and (self.config.follow_muzon or room.id in self.config.voice_channel_ids)
        ):
            return room
        return None

    def _voice_is_live(self, room) -> bool:
        vc = room.guild.voice_client
        if vc is None or not vc.is_connected() or getattr(vc.channel, "id", None) != room.id:
            return False
        member = room.guild.me
        voice = member.voice if member is not None else None
        return bool(
            voice is not None and not voice.deaf and not voice.self_deaf
            and vc.is_dave_connection()
        )

    def _room_users(self, room) -> frozenset[int]:
        ignored = self.config.ignored_bot_ids | {self.config.muzon_id, self.config.bot_id}
        humans = frozenset(member.id for member in room.members if not member.bot)
        return humans - ignored if humans <= self.config.opted_in_user_ids else frozenset()

    def _invalidate(self):
        self.generation += 1
        self.allowed_user_ids = frozenset()
        self._room_id = None
        while True:
            try:
                self._frames.get_nowait()
            except Empty:
                break

    async def on_ready(self):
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
            if self.is_closed() or not self.is_ready() or not self._gateway_available:
                return
            guild = self.get_guild(self.config.guild_id)
            vc = guild.voice_client if guild is not None else None
            room = self._expected_room()
            if room is None:
                if vc is not None or self._room_id is not None:
                    self._invalidate()
                if vc is not None:
                    await vc.disconnect(force=True)
                return
            if vc is not None and (
                not vc.is_connected() or getattr(vc.channel, "id", None) != room.id
            ):
                self._invalidate()
                await vc.disconnect(force=True)
                vc = None
            if vc is None:
                vc = await room.connect(cls=_MutedVoiceClient, timeout=12.0)
                if not self._gateway_available or self._expected_room() != room:
                    await vc.disconnect(force=True)
                    return
            users = self._room_users(room) if self._voice_is_live(room) else frozenset()
            if self._room_id == room.id and users == self.allowed_user_ids and vc.is_recording():
                return

            self._invalidate()
            if vc.is_recording():
                vc.stop_recording()
            if not users:
                return
            self._room_id = room.id
            self.allowed_user_ids = users
            try:
                vc.start_recording(_LiveSink(self, self.generation))
            except Exception:
                self._invalidate()
                raise

    def _recognize(self, generation, frames, overflow):
        commands = []
        if self._worker_generation != generation or overflow:
            self.engine.reset()
            self._worker_generation = generation
        if overflow:
            return commands
        for frame_generation, uid, seen_at, pcm in frames:
            if generation != self.generation or self._overflow:
                self.engine.reset()
                return []
            if frame_generation != generation:
                continue
            if time.monotonic() - seen_at > _MAX_AUDIO_AGE:
                self.engine.reset(uid)
                continue
            # Use when Discord delivered this frame, not when inference caught up.
            commands.extend(self.engine.feed(uid, _downsample(pcm), seen_at=seen_at))
        if generation != self.generation or self._overflow:
            self.engine.reset()
            return []
        commands.extend(self.engine.tick())
        return commands if generation == self.generation and not self._overflow else []

    async def _audio_pump(self):
        loop = asyncio.get_running_loop()
        while True:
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
                frames.clear()
                while True:
                    try:
                        self._frames.get_nowait()
                    except Empty:
                        break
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
            await asyncio.sleep(0.05)

    async def _relay(self, user_id, action, generation, query=None):
        if (
            action not in {"skip", "play", "playlist_next"} or generation != self.generation
            or not self.is_ready() or not self._gateway_available or self._overflow
        ):
            return
        room = self._expected_room()
        if (
            room is None or room.id != self._room_id or not self._voice_is_live(room)
            or user_id not in self.allowed_user_ids or user_id not in self._room_users(room)
        ):
            return
        envelope = dict(guild_id=room.guild.id, voice_channel_id=room.id, user_id=user_id)
        try:
            if action == "play":
                content, _metadata = encode_play(**envelope, query=query)
            elif query is None:
                encode = encode_skip if action == "skip" else encode_playlist_next
                content, _metadata = encode(**envelope)
            else:
                return
        except ProtocolError:
            return
        # This branch is a locked preview: there is intentionally no Discord
        # message send path, even if a caller mutates configuration at runtime.
        log.info("Preview: recognized %s; no Discord message sent.", action)
        if action == "play" and self.config.preview_print_track_title:
            log.info("Preview: recognized track title %r.", content)

    async def close(self):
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
    if not config.dry_run:
        raise ValueError("This preview cannot send commands: keep DRY_RUN enabled")
    client = make_client(config, engine)
    client.run(config.token)
    if client._identity_rejected:
        raise RuntimeError("Discord token does not belong to configured remote bot")


