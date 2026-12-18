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


def _flag(env: Mapping[str, str], key: str, default: str) -> bool:
    value = env.get(key, default).strip().lower()
    if value not in {"true", "false"}:
        raise ConfigError(f"{key} must be true or false")
    return value == "true"


@dataclass(frozen=True)
class SpeechSettings:
    asr_backend: str
    model_dir: Path
    preview_print_track_title: bool

    @classmethod
    def from_env(cls, mapping: Mapping[str, str] | None = None) -> "SpeechSettings":
        env = os.environ if mapping is None else mapping
        if not _flag(env, "DRY_RUN", "true"):
            raise ConfigError("DRY_RUN=false is disabled on this preview branch")
        backend = env.get("ASR_BACKEND", "gigaam").strip().lower()
        if backend not in {"gigaam", "vosk"}:
            raise ConfigError("ASR_BACKEND must be gigaam or vosk")
        default_dir = (
            env.get("VOSK_MODEL_DIR", "models/vosk-model-small-ru-0.22")
            if backend == "vosk" else "models/gigaam-v3-ctc-int8"
        )
        model_path = env.get("ASR_MODEL_DIR", default_dir).strip()
        if not model_path:
            raise ConfigError("ASR_MODEL_DIR cannot be empty")
        return cls(backend, Path(model_path), _flag(env, "PREVIEW_PRINT_TRACK_TITLE", "false"))


@dataclass(frozen=True)
class Config:
    token: str = field(repr=False)
    bot_id: int
    muzon_id: int
    ignored_bot_ids: frozenset[int]
    guild_id: int
    request_channel_id: int | None
    voice_channel_ids: frozenset[int]
    opted_in_user_ids: frozenset[int]
    dry_run: bool
    model_dir: Path
    asr_backend: str = "gigaam"
    preview_print_track_title: bool = False
    follow_muzon: bool = False
    consent_role_name: str | None = None

    @classmethod
    def from_env(cls, mapping: Mapping[str, str] | None = None) -> "Config":
        env = os.environ if mapping is None else mapping
        speech = SpeechSettings.from_env(env)
        token = env.get("DISCORD_TOKEN", "").strip()
        if not token or any(char.isspace() for char in token):
            raise ConfigError("DISCORD_TOKEN must be supplied in the environment")
        pult = parse_id(env.get("PULT_BOT_ID", "").strip(), "PULT_BOT_ID")
        muzon = parse_id(env.get("MUZON_BOT_ID", "").strip(), "MUZON_BOT_ID")
        ignored = _ids(env.get("IGNORE_BOT_IDS", ""), "IGNORE_BOT_IDS",
                       required=False, max_count=32)
        follow = _flag(env, "FOLLOW_MUZON", "false")
        role = env.get("CONSENT_ROLE_NAME", "").strip() or None
        if role and (len(role) > 100 or any(ord(char) < 32 or ord(char) == 127 for char in role)):
            raise ConfigError("CONSENT_ROLE_NAME must be a valid Discord role name")
        # Role mode replaces rather than widens the manual list.
        users = frozenset() if role else _ids(
            env.get("OPTED_IN_USER_IDS", ""), "OPTED_IN_USER_IDS", required=False, max_count=16
        )
        voice = _ids(env.get("ALLOWED_VOICE_CHANNEL_IDS", ""), "ALLOWED_VOICE_CHANNEL_IDS",
                     required=not follow, max_count=16)
        request_value = env.get("REQUEST_CHANNEL_ID", "").strip()
        request_channel = parse_id(request_value, "REQUEST_CHANNEL_ID") if request_value else None
        if pult == muzon or {pult, muzon} & ignored:
            raise ConfigError("Pult, Muzon and ignored bot IDs must be distinct")
        if users & (ignored | {pult, muzon}):
            raise ConfigError("OPTED_IN_USER_IDS must contain only human users")
        if request_channel in voice:
            raise ConfigError("REQUEST_CHANNEL_ID cannot also be a voice channel")
        return cls(
            token=token,
            bot_id=pult,
            muzon_id=muzon,
            ignored_bot_ids=ignored,
            guild_id=parse_id(env.get("DISCORD_GUILD_ID", "").strip(), "DISCORD_GUILD_ID"),
            request_channel_id=request_channel,
            voice_channel_ids=voice,
            opted_in_user_ids=users,
            dry_run=True,
            model_dir=speech.model_dir,
            asr_backend=speech.asr_backend,
            preview_print_track_title=speech.preview_print_track_title,
            follow_muzon=follow,
            consent_role_name=role,
        )

