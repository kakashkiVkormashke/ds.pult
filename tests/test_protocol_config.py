from dataclasses import replace
from hashlib import sha256
import json
import unittest

from ds_pult.config import Config, ConfigError, MUZON_REQUEST_CHANNEL_ID, TRUSTED_PULT_BOT_ID
from ds_pult.protocol import (
    PREFIX, ProtocolError, ReplayGuard, decode_relay, decode_skip, encode_play,
    encode_playlist_next, encode_skip,
)

NOW = 1_800_000_000
ENV = {
    "DISCORD_TOKEN": "dummy-testing-token",
    "PULT_BOT_ID": "101",
    "MUZON_BOT_ID": "102",
    "IGNORE_BOT_IDS": "103",
    "DISCORD_GUILD_ID": "201",
    "REQUEST_CHANNEL_ID": "202",
    "ALLOWED_VOICE_CHANNEL_IDS": "203, 204",
    "OPTED_IN_USER_IDS": "105, 106",
}
LIVE_ENV = ENV | {
    "DRY_RUN": "false",
    "PULT_BOT_ID": str(TRUSTED_PULT_BOT_ID),
    "REQUEST_CHANNEL_ID": str(MUZON_REQUEST_CHANNEL_ID),
}


def wire(data):
    return PREFIX + json.dumps(data)


class ConfigTest(unittest.TestCase):
    def test_valid_config_and_gate(self):
        config = Config.from_env(ENV)
        self.assertTrue(config.dry_run)
        self.assertNotIn(ENV["DISCORD_TOKEN"], repr(config))
        self.assertEqual(config.voice_channel_ids, {203, 204})
        self.assertEqual(config.opted_in_user_ids, {105, 106})
        # A preview does not require the receiver's text channel.
        self.assertIsNone(Config.from_env(ENV | {"REQUEST_CHANNEL_ID": ""}).request_channel_id)
        # Existing preview environments keep running without enabling sensitive logs.
        self.assertFalse(Config.from_env(ENV | {"PREVIEW_PRINT_TRACK_TITLE": "true"}).preview_print_track_title)

    def test_live_requires_explicit_compatible_receiver_settings(self):
        config = Config.from_env(LIVE_ENV | {"DISCORD_GUILD_ID": str((1 << 64) - 1)})
        self.assertFalse(config.dry_run)
        self.assertEqual(config.bot_id, 1429436818499047484)
        self.assertEqual(config.request_channel_id, 1429229290540503061)
        self.assertEqual(config.guild_id, (1 << 64) - 1)
        self.assertFalse(config.preview_print_track_title)
        for key in ("PULT_BOT_ID", "REQUEST_CHANNEL_ID", "DISCORD_GUILD_ID"):
            with self.subTest(key=key, missing=True), self.assertRaisesRegex(ConfigError, key):
                Config.from_env({k: v for k, v in LIVE_ENV.items() if k != key})
        for key, value in (("PULT_BOT_ID", "104"), ("REQUEST_CHANNEL_ID", "999"),
                           ("REQUEST_CHANNEL_ID", "private-invalid-input"),
                           ("DISCORD_GUILD_ID", "0"), ("DRY_RUN", "invalid-mode"),
                           ("PREVIEW_PRINT_TRACK_TITLE", "true")):
            with self.subTest(key=key), self.assertRaisesRegex(ConfigError, key) as caught:
                Config.from_env(LIVE_ENV | {key: value})
            self.assertNotIn("private-invalid-input", str(caught.exception))
        with self.assertRaisesRegex(ConfigError, "REQUEST_CHANNEL_ID"):
            Config.from_env(LIVE_ENV | {"ALLOWED_VOICE_CHANNEL_IDS": str(MUZON_REQUEST_CHANNEL_ID)})

    def test_live_follow_role_keeps_existing_consent_semantics(self):
        opts = LIVE_ENV | {"FOLLOW_MUZON": "true", "CONSENT_ROLE_NAME": "Чупеп"}
        for settings in (opts | {"ALLOWED_VOICE_CHANNEL_IDS": ""},
                         {k: v for k, v in opts.items() if k != "ALLOWED_VOICE_CHANNEL_IDS"}):
            cfg = Config.from_env(settings)
            self.assertTrue(cfg.follow_muzon)
            self.assertFalse(cfg.dry_run)
            self.assertFalse(cfg.voice_channel_ids)
            self.assertEqual(cfg.consent_role_name, "Чупеп")
            self.assertFalse(cfg.opted_in_user_ids)
            with self.assertRaisesRegex(ConfigError, "ALLOWED_VOICE_CHANNEL_IDS"):
                Config.from_env(settings | {"FOLLOW_MUZON": "false"})
        cfg = Config.from_env(opts)
        self.assertTrue(cfg.follow_muzon)
        self.assertEqual(cfg.consent_role_name, "Чупеп")
        self.assertFalse(cfg.opted_in_user_ids)
        self.assertEqual(cfg.voice_channel_ids, {203, 204})

    def test_live_validation_also_applies_to_manually_built_configuration(self):
        cfg = Config.from_env(LIVE_ENV)
        for override in ({"dry_run": None}, {"bot_id": 104}, {"request_channel_id": None},
                         {"guild_id": False}, {"guild_id": 1 << 64},
                         {"voice_channel_ids": frozenset()}, {"voice_channel_ids": frozenset({MUZON_REQUEST_CHANNEL_ID})},
                         {"preview_print_track_title": True}):
            with self.subTest(override=override), self.assertRaises(ConfigError):
                replace(cfg, **override).validate_relay_mode()

    def test_live_follow_manual_config_cannot_follow_self_or_an_invalid_id(self):
        cfg = replace(Config.from_env(LIVE_ENV), follow_muzon=True, voice_channel_ids=frozenset())
        cfg.validate_relay_mode()
        for identity in (None, True, 0, 1 << 64, cfg.bot_id, next(iter(cfg.ignored_bot_ids))):
            with self.subTest(identity=identity), self.assertRaisesRegex(ConfigError, "MUZON_BOT_ID"):
                replace(cfg, muzon_id=identity).validate_relay_mode()
        with self.assertRaisesRegex(ConfigError, "ALLOWED_VOICE_CHANNEL_IDS"):
            replace(cfg, follow_muzon="true").validate_relay_mode()

    def test_missing_and_invalid_configuration_fails_closed(self):
        for key, value in [
            ("DRY_RUN", "yes"), ("DISCORD_TOKEN", " "),
            ("PULT_BOT_ID", "102"),
            ("OPTED_IN_USER_IDS", "103"), ("REQUEST_CHANNEL_ID", "203"),
            ("ALLOWED_VOICE_CHANNEL_IDS", "204,204"),
            ("PULT_BOT_ID", str(1 << 64)), ("DISCORD_GUILD_ID", "0201"),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ConfigError):
                Config.from_env(ENV | {key: value})

    def test_explicit_follow_mode_and_empty_consents(self):
        cfg = Config.from_env(ENV | {"FOLLOW_MUZON":"true", "ALLOWED_VOICE_CHANNEL_IDS":"", "OPTED_IN_USER_IDS":""})
        self.assertTrue(cfg.follow_muzon)
        self.assertFalse(cfg.voice_channel_ids)
        self.assertFalse(cfg.opted_in_user_ids)
        self.assertTrue(cfg.dry_run)
        self.assertFalse(Config.from_env(ENV).follow_muzon)
        for values in [{"FOLLOW_MUZON":"yes"}, {"ALLOWED_VOICE_CHANNEL_IDS":""}]:
            with self.assertRaises(ConfigError):
                Config.from_env(ENV | values)


class ProtocolTest(unittest.TestCase):
    def make(self, now=NOW):
        return encode_skip(guild_id=201, voice_channel_id=203, user_id=105, now=now)

    def test_roundtrip(self):
        content, footer = self.make()
        self.assertEqual(content, "скип")
        self.assertNotIn("@", footer)
        relay = decode_skip(content, footer, now=NOW)
        self.assertEqual((relay.guild_id, relay.voice_channel_id, relay.user_id),
                         (201, 203, 105))
        self.assertEqual(relay.ts, NOW)
        self.assertNotEqual(decode_skip(*self.make(), now=NOW).nonce, relay.nonce)

    def test_playlist_next_is_not_skip_and_has_no_query(self):
        content, footer = encode_playlist_next(
            guild_id=201, voice_channel_id=203, user_id=105, now=NOW)
        self.assertEqual(content, "дальше")
        payload = json.loads(footer[len(PREFIX):])
        self.assertNotIn("query", payload)
        self.assertNotIn("query_sha256", payload)
        relay = decode_relay(content, footer, now=NOW)
        self.assertEqual(relay.command, "playlist_next")
        self.assertIsNone(relay.query)
        with self.assertRaises(ProtocolError):
            decode_skip(content, footer, now=NOW)
        with self.assertRaises(ProtocolError):
            decode_relay("скип", footer, now=NOW)
        with self.assertRaises(ProtocolError):
            decode_relay("дальше", wire(payload | {"query": "Кино"}), now=NOW)

    def test_expiry_and_clock_skew(self):
        for time_offset in (-21, 4):
            with self.assertRaises(ProtocolError):
                decode_skip(*self.make(NOW + time_offset), now=NOW)
        for time_offset in (-20, 3):
            decode_skip(*self.make(NOW + time_offset), now=NOW)

    def test_strict_footer(self):
        content, footer = self.make()
        data = json.loads(footer[len(PREFIX):])
        for bad in [
            footer.replace('"command":', '"command":"skip","command":'),
            footer + " " * 769, footer + "\n", "", footer[len(PREFIX):],
            wire(data | {"transcript": "some speech"}),
            wire(data | {"user_id": 105}),
            wire(data | {"command": "play"}),
            wire(data | {"nonce": "@everyone"}),
            wire(data | {"ts": True}),
            wire({k: v for k, v in data.items() if k != "ts"}),
        ]:
            with self.subTest(bad=bad[:25]), self.assertRaises(ProtocolError):
                decode_skip(content, bad, now=NOW)

    def test_nonce_replay_expires_and_fails_closed_at_capacity(self):
        guard = ReplayGuard(maximum=1)
        first = decode_skip(*self.make(), now=NOW)
        second = decode_skip(*self.make(), now=NOW)
        self.assertTrue(guard.claim(first, now=NOW))
        self.assertFalse(guard.claim(first, now=NOW))
        self.assertFalse(guard.claim(second, now=NOW))
        self.assertFalse(guard.claim(first, now=NOW + 21))
        third = decode_skip(*self.make(NOW + 21), now=NOW + 21)
        self.assertTrue(guard.claim(third, now=NOW + 21))


class PlayTest(unittest.TestCase):
    def make(self, query):
        return encode_play(guild_id=201, voice_channel_id=203, user_id=105,
                           query=query, now=NOW)

    def test_title_roundtrip_without_filtering_language_or_normalizing(self):
        for title in ('это да это нет', '  AC/DC — Fucking Music / ёж ＦＥＡＴ. «Кино»  '):
            content, footer = self.make(title)
            self.assertEqual(content, title)
            self.assertNotIn(PREFIX, content)
            self.assertNotIn(title, footer)
            self.assertEqual(json.loads(footer[len(PREFIX):])["query_sha256"],
                             sha256(title.encode()).hexdigest())
            relay = decode_relay(content, footer, now=NOW)
            self.assertEqual(relay.command, "play")
            self.assertEqual(relay.query, title)
            self.assertEqual(relay.user_id, 105)
            with self.assertRaises(ProtocolError):
                decode_skip(content, footer, now=NOW)

    def test_non_titles_dropped_on_both_sides(self):
        _, footer = self.make("Кино")
        baseline = json.loads(footer[len(PREFIX):])
        for bad in [
            "", "   ", "a" * 121, "https://youtu.be/id", "youtu.be/id",
            "//example.org/music", "127.0.0.1/x", "ytsearch20://words",
            "discord:123", "@everyone", "＠here", "<@123>", "<@&123>",
            "Кино\nскип", "слово\u202eскрыто", "пол\u2028строки", "`format`",
        ]:
            with self.subTest(bad=bad), self.assertRaises(ProtocolError):
                self.make(bad)
            with self.subTest(bad=bad), self.assertRaises(ProtocolError):
                decode_relay(bad, wire(baseline | {"query_sha256": sha256(bad.encode()).hexdigest()}),
                             now=NOW)

    def test_query_is_required_for_play_and_forbidden_for_skip(self):
        _, footer = self.make("Кино")
        baseline = json.loads(footer[len(PREFIX):])
        with self.assertRaises(ProtocolError):
            decode_relay("Кино", wire({k: v for k, v in baseline.items() if k != "query_sha256"}), now=NOW)
        with self.assertRaises(ProtocolError):
            decode_relay("скип", wire(baseline | {"command": "skip"}), now=NOW)

    def test_content_cannot_disagree_or_embed_metadata(self):
        visible, footer = self.make("Кино")
        for changed in ("скип", "поставь Кино", visible + " ", visible + "\n" + footer):
            with self.subTest(changed=changed), self.assertRaises(ProtocolError):
                decode_relay(changed, footer, now=NOW)
        with self.assertRaises(ProtocolError):
            decode_relay(visible, "", now=NOW)

