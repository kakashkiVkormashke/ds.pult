"""Private, environment-only deployment configuration."""
from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path
import re

_MAX_ID = (1 << 64) - 1
_ID = re.compile(r"[1-9][0-9]{0,19}")


# This receiver admits exactly this sender and this text channel. These public
# Discord IDs are compatibility checks, never defaults, secrets or consent.
TRUSTED_PULT_BOT_ID = 1429436818499047484
MUZON_REQUEST_CHANNEL_ID = 1429229290540503061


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
    if not raw.strip():
        if required:
            raise ConfigError(f"{label} must contain at least one Discord ID")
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
    def for_probe(cls, mapping: Mapping[str, str] | None = None) -> "SpeechSettings":
        """The local WAV probe never starts in live mode or needs a Discord token."""
        env = os.environ if mapping is None else mapping
        if not _flag(env, "DRY_RUN", "true"):
            raise ConfigError("--probe-wav is offline only: use DRY_RUN=true, not DRY_RUN=false")
        return cls.from_env(env)

    @classmethod
    def from_env(cls, mapping: Mapping[str, str] | None = None) -> "SpeechSettings":
        env = os.environ if mapping is None else mapping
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

    def validate_relay_mode(self) -> None:
        """Check the explicit live target at startup and for manually built configs."""
        if self.dry_run is True:
            return
        if self.dry_run is not False:
            raise ConfigError("DRY_RUN must be true or false")
        if type(self.guild_id) is not int or not 1 <= self.guild_id <= _MAX_ID:
            raise ConfigError("DISCORD_GUILD_ID must be a positive Discord ID")
        if type(self.bot_id) is not int or self.bot_id != TRUSTED_PULT_BOT_ID:
            raise ConfigError("PULT_BOT_ID must match the sender trusted by Muzon in live mode")
        if type(self.request_channel_id) is not int or self.request_channel_id != MUZON_REQUEST_CHANNEL_ID:
            raise ConfigError("REQUEST_CHANNEL_ID must match Muzon's configured text channel in live mode")
        if self.follow_muzon is not True and not self.voice_channel_ids:
            raise ConfigError("ALLOWED_VOICE_CHANNEL_IDS must contain at least one voice channel in fixed live mode")
        if self.follow_muzon is True and (
            type(self.muzon_id) is not int or not 1 <= self.muzon_id <= _MAX_ID
            or self.muzon_id == self.bot_id or self.muzon_id in self.ignored_bot_ids
        ):
            raise ConfigError("MUZON_BOT_ID must be a distinct Discord bot ID when following in live mode")
        if self.request_channel_id in self.voice_channel_ids:
            raise ConfigError("REQUEST_CHANNEL_ID cannot also be a voice channel")
        if self.preview_print_track_title is not False:
            raise ConfigError("PREVIEW_PRINT_TRACK_TITLE must be false in live mode")

    @classmethod
    def from_env(cls, mapping: Mapping[str, str] | None = None) -> "Config":
        env = os.environ if mapping is None else mapping
        dry_run = _flag(env, "DRY_RUN", "true")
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
        config = cls(
            token=token,
            bot_id=pult,
            muzon_id=muzon,
            ignored_bot_ids=ignored,
            guild_id=parse_id(env.get("DISCORD_GUILD_ID", "").strip(), "DISCORD_GUILD_ID"),
            request_channel_id=request_channel,
            voice_channel_ids=voice,
            opted_in_user_ids=users,
            dry_run=dry_run,
            model_dir=speech.model_dir,
            asr_backend=speech.asr_backend,
            # Accept a legacy preview env unchanged, but never enable title logs.
            # In live mode pass the requested flag to validation so it fails loudly.
            preview_print_track_title=False if dry_run else speech.preview_print_track_title,
            follow_muzon=follow,
            consent_role_name=role,
        )
        config.validate_relay_mode()
        return config

