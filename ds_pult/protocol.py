"""Narrow wire contract for human-attributed, authenticated Discord relays.

Payloads are NOT authentication. Check sender, webhook, actual guild and text
channel using Discord's message metadata before decoding. Then verify the live
voice states of both bots and the opted-in nonbot human against the same voice
channel before claiming the nonce and dispatching through Muzon's typed
command handlers. For play, search by title, never pass into a text parser or
shell and never interpret the query as a URL or provider directive.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import re
import secrets
import time
import unicodedata
from typing import NamedTuple

from .config import ConfigError, parse_id

PREFIX = "DS_PULT_V1 "
MAX_AGE_SECONDS = 20
MAX_CLOCK_SKEW_SECONDS = 3
_MAX_METADATA_LENGTH = 768
MAX_QUERY_LENGTH = 120
# Reject schemes, conventional hostnames/IP literals, and provider directives.
# Use the normalized form only for validation; never rewrite the payload.
_NON_TITLE = re.compile(
    r"(?i)(?:[a-z][a-z0-9+.-]*://|www\.|//|@(?:everyone|here)\b"
    r"|(?:https?|ftp|file|discord|data|javascript|ytsearch|scsearch|ytsearchdate)\s*:"
    r"|(?:[\w-]+\.)+[a-z]{2,63}\b"
    r"|\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b)"
)
_NONCE = re.compile(r"[0-9a-f]{24}")
_QUERY_DIGEST = re.compile(r"[0-9a-f]{64}")
_FIELDS = {"command", "guild_id", "voice_channel_id", "user_id", "ts", "nonce"}
_CONTROL_CONTENT = {"skip": "скип", "playlist_next": "дальше"}


class ProtocolError(ValueError):
    """Invalid or out-of-scope relay."""


@dataclass(frozen=True)
class SkipRelay:
    guild_id: int
    voice_channel_id: int
    user_id: int
    ts: int
    nonce: str


@dataclass(frozen=True)
class Relay(SkipRelay):
    command: str
    query: str | None


def _query(value: object) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_QUERY_LENGTH or not value.strip():
        raise ProtocolError("Invalid track title length")
    checked = unicodedata.normalize("NFKC", value)
    if (any(unicodedata.category(char).startswith("C")
            or unicodedata.category(char) in {"Zl", "Zp"} for char in checked)
            or any(char in checked for char in "<>`")
            or _NON_TITLE.search(checked)):
        raise ProtocolError("A plain track title is required")
    return value


def _query_digest(query: str) -> str:
    return sha256(query.encode("utf-8")).hexdigest()


def _id(value: object, name: str) -> int:
    try:
        return parse_id(value, name)
    except ConfigError as exc:
        raise ProtocolError(str(exc)) from exc


class RelayMessage(NamedTuple):
    """Plain message content and a separate service embed footer."""
    content: str
    metadata: str


def _encode(*, command: str, guild_id: int, voice_channel_id: int, user_id: int,
            query: str | None, now: float | None) -> RelayMessage:
    fields = {"guild_id": str(guild_id), "voice_channel_id": str(voice_channel_id),
              "user_id": str(user_id)}
    for label, value in fields.items():
        _id(value, label)
    fields.update(command=command, ts=int(time.time() if now is None else now),
                  nonce=secrets.token_hex(12))
    if command == "play":
        query = _query(query)
        fields["query_sha256"] = _query_digest(query)
    metadata = json.dumps(fields, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return RelayMessage(query if query is not None else _CONTROL_CONTENT[command],
                        PREFIX + metadata)


def encode_skip(*, guild_id: int, voice_channel_id: int, user_id: int,
                now: float | None = None) -> RelayMessage:
    return _encode(command="skip", guild_id=guild_id, voice_channel_id=voice_channel_id,
                   user_id=user_id, query=None, now=now)


def encode_playlist_next(*, guild_id: int, voice_channel_id: int, user_id: int,
                         now: float | None = None) -> RelayMessage:
    return _encode(command="playlist_next", guild_id=guild_id, voice_channel_id=voice_channel_id,
                   user_id=user_id, query=None, now=now)


def encode_play(*, guild_id: int, voice_channel_id: int, user_id: int, query: str,
                now: float | None = None) -> RelayMessage:
    return _encode(command="play", guild_id=guild_id, voice_channel_id=voice_channel_id,
                   user_id=user_id, query=query, now=now)


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError("Duplicate relay field")
        result[key] = value
    return result


def decode_relay(content: str, metadata: str, *, now: float | None = None) -> Relay:
    """Validate both plain message content and the independent metadata footer."""
    if (not isinstance(content, str) or not isinstance(metadata, str)
            or len(content) > MAX_QUERY_LENGTH or len(metadata) > _MAX_METADATA_LENGTH
            or "\n" in metadata or "\r" in metadata
            or not metadata.startswith(PREFIX)):
        raise ProtocolError("Unrecognized relay frame")
    try:
        data = json.loads(metadata[len(PREFIX):], object_pairs_hook=_unique_pairs)
    except (ValueError, RecursionError) as exc:
        raise ProtocolError("Invalid relay JSON") from exc
    if not isinstance(data, dict) or data.get("command") not in ("skip", "play", "playlist_next"):
        raise ProtocolError("Unexpected relay command")
    command = data["command"]
    required = _FIELDS | {"query_sha256"} if command == "play" else _FIELDS
    if set(data) != required:
        raise ProtocolError("Unexpected relay fields")
    query = None
    if command == "play":
        query = _query(content)
        digest = data["query_sha256"]
        if (not isinstance(digest, str) or not _QUERY_DIGEST.fullmatch(digest)
                or not secrets.compare_digest(_query_digest(query), digest)):
            raise ProtocolError("Relay title does not match plain message content")
    elif content != _CONTROL_CONTENT[command]:
        raise ProtocolError("Relay action does not match plain message content")
    ts, nonce = data["ts"], data["nonce"]
    current = time.time() if now is None else now
    if (type(ts) is not int or ts <= 0 or current - ts > MAX_AGE_SECONDS
            or ts - current > MAX_CLOCK_SKEW_SECONDS):
        raise ProtocolError("Relay outside the allowed time window")
    if not isinstance(nonce, str) or not _NONCE.fullmatch(nonce):
        raise ProtocolError("Invalid relay nonce")
    return Relay(_id(data["guild_id"], "guild_id"),
                 _id(data["voice_channel_id"], "voice_channel_id"),
                 _id(data["user_id"], "user_id"), ts, nonce, command, query)


def decode_skip(content: str, metadata: str, *, now: float | None = None) -> SkipRelay:
    relay = decode_relay(content, metadata, now=now)
    if relay.command != "skip":
        raise ProtocolError("Expected skip relay")
    return SkipRelay(relay.guild_id, relay.voice_channel_id, relay.user_id,
                     relay.ts, relay.nonce)


class ReplayGuard:
    """Bounded nonce deduplication for a single receiving process.

    Call in the event loop, after all live checks, immediately before dispatch.
    A multi-worker receiver should instead use a shared atomic TTL store.
    """

    def __init__(self, maximum: int = 1024) -> None:
        if maximum < 1:
            raise ValueError("maximum must be positive")
        self._maximum = maximum
        self._seen: dict[str, float] = {}

    def claim(self, relay: SkipRelay, *, now: float | None = None) -> bool:
        current = time.time() if now is None else now
        for nonce, expires in tuple(self._seen.items()):
            if expires < current:
                del self._seen[nonce]
        expires = relay.ts + MAX_AGE_SECONDS
        if (expires < current or relay.ts - current > MAX_CLOCK_SKEW_SECONDS
                or relay.nonce in self._seen or len(self._seen) >= self._maximum):
            return False
        self._seen[relay.nonce] = expires
        return True
