"""Private, environment-only deployment configuration."""
from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path
import re

_MAX_ID = (1 << 64) - 1
_ID = re.compile(r"[1-9][0-9]{0,19}")


class ConfigError(ValueError):
    """Raised with a variable name, never a secret or its value."""


def parse_id(value: object, label: str) -> int:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ConfigError(f"{label} must be a positive decimal Discord ID")
    number = int(value)
    if number > _MAX_ID:
        raise ConfigError(f"{label} exceeds the Discord ID range")
    return number


def _ids(raw: str, label: str, *, required: bool, max_count: int) -> frozenset[int]:
    if not raw.strip() and not required:
        return frozenset()
    values = raw.split(",")
    if len(values) > max_count:
        raise ConfigError(f"{label} supports at most {max_count} IDs")
    parsed = frozenset(parse_id(value.strip(), label) for value in values)
    if len(parsed) != len(values):
        raise ConfigError(f"{label} contains duplicate IDs")
    return parsed


@dataclass(frozen=True)
class Config:
    token: str = field(repr=False)
    bot_id: int
    muzon_id: int
    ignored_bot_ids: frozenset[int]
    guild_id: int
    request_channel_id: int
    voice_channel_ids: frozenset[int]
    opted_in_user_ids: frozenset[int]
    dry_run: bool
    model_dir: Path

    @classmethod
    def from_env(cls, mapping: Mapping[str, str] | None = None) -> "Config":
        env = os.environ if mapping is None else mapping
        token = env.get("DISCORD_TOKEN", "").strip()
        if not token or any(char.isspace() for char in token):
            raise ConfigError("DISCORD_TOKEN must be supplied in the environment")
        dry = env.get("DRY_RUN", "true").strip().lower()
        if dry not in {"true", "false"}:
            raise ConfigError("DRY_RUN must be true or false")
        pult = parse_id(env.get("PULT_BOT_ID", "").strip(), "PULT_BOT_ID")
        muzon = parse_id(env.get("MUZON_BOT_ID", "").strip(), "MUZON_BOT_ID")
        ignored = _ids(env.get("IGNORE_BOT_IDS", ""), "IGNORE_BOT_IDS",
                       required=False, max_count=32)
        users = _ids(env.get("OPTED_IN_USER_IDS", ""), "OPTED_IN_USER_IDS",
                     required=True, max_count=16)
        voice = _ids(env.get("ALLOWED_VOICE_CHANNEL_IDS", ""), "ALLOWED_VOICE_CHANNEL_IDS",
                     required=True, max_count=16)
        request_channel = parse_id(env.get("REQUEST_CHANNEL_ID", "").strip(), "REQUEST_CHANNEL_ID")
        if pult == muzon or {pult, muzon} & ignored:
            raise ConfigError("Pult, Muzon and ignored bot IDs must be distinct")
        if users & (ignored | {pult, muzon}):
            raise ConfigError("OPTED_IN_USER_IDS must contain only human users")
        if request_channel in voice:
            raise ConfigError("REQUEST_CHANNEL_ID cannot also be a voice channel")
        model_path = env.get("VOSK_MODEL_DIR", "models/vosk-model-small-ru-0.22").strip()
        if not model_path:
            raise ConfigError("VOSK_MODEL_DIR cannot be empty")
        return cls(
            token=token,
            bot_id=pult,
            muzon_id=muzon,
            ignored_bot_ids=ignored,
            guild_id=parse_id(env.get("DISCORD_GUILD_ID", "").strip(), "DISCORD_GUILD_ID"),
            request_channel_id=request_channel,
            voice_channel_ids=voice,
            opted_in_user_ids=users,
            dry_run=dry == "true",
            model_dir=Path(model_path),
        )
