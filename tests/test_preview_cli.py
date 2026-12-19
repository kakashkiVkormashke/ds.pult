import io
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch
import wave

from ds_pult.__main__ import main
from ds_pult.config import ConfigError, MUZON_REQUEST_CHANNEL_ID, SpeechSettings, TRUSTED_PULT_BOT_ID


class PreviewCliTests(unittest.TestCase):
    def test_preview_uses_giga_am_by_default_and_explicit_vosk_for_comparison(self):
        default = SpeechSettings.from_env({})
        self.assertEqual(default.asr_backend, "gigaam")
        self.assertEqual(default.model_dir, Path("models/gigaam-v3-ctc-int8"))
        self.assertFalse(default.preview_print_track_title)
        alternate = SpeechSettings.from_env({
            "ASR_BACKEND": "vosk", "VOSK_MODEL_DIR": "models/local",
            "PREVIEW_PRINT_TRACK_TITLE": "true",
        })
        self.assertEqual(alternate.asr_backend, "vosk")
        self.assertEqual(alternate.model_dir, Path("models/local"))
        self.assertTrue(alternate.preview_print_track_title)
        for settings in ({"DRY_RUN": "false"}, {"ASR_BACKEND": "remote"},
                         {"PREVIEW_PRINT_TRACK_TITLE": "yes"}):
            with self.assertRaises(ConfigError):
                SpeechSettings.for_probe(settings)

    def test_check_config_reports_mode_without_loading_model_or_connecting(self):
        with tempfile.TemporaryDirectory() as directory:
            for filename in ("config.json", "v3_vocab.txt", "v3_ctc.int8.onnx"):
                (Path(directory) / filename).touch()
            env = {"DISCORD_TOKEN": "fixture",
                   "PULT_BOT_ID": str(TRUSTED_PULT_BOT_ID), "MUZON_BOT_ID": "102",
                   "DISCORD_GUILD_ID": "201", "REQUEST_CHANNEL_ID": str(MUZON_REQUEST_CHANNEL_ID),
                   "ALLOWED_VOICE_CHANNEL_IDS": "203", "OPTED_IN_USER_IDS": "105",
                   "ASR_MODEL_DIR": directory}
            for settings, mode in ((env, "dry-run"), (env | {"DRY_RUN": "false"}, "live")):
                with (self.subTest(mode=mode),
                      patch.dict(os.environ, settings, clear=True),
                      patch.dict("sys.modules", {"ds_pult.discord_bot": None}),
                      patch("ds_pult.__main__._build_engine") as build,
                      redirect_stdout(io.StringIO()) as out):
                    self.assertEqual(main(["--check-config"]), 0)
                    self.assertIn(mode, out.getvalue())
                    self.assertIn("Discord не подключён", out.getvalue())
                    self.assertNotIn(env["REQUEST_CHANNEL_ID"], out.getvalue())
                    self.assertNotIn(env["DISCORD_TOKEN"], out.getvalue())
                    build.assert_not_called()

    def test_probe_uses_no_discord_token_or_connect_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("config.json", "v3_vocab.txt", "v3_ctc.int8.onnx"):
                (root / name).touch()
            sample = root / "own.wav"
            with wave.open(str(sample), "wb") as file:
                file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                file.writeframes(b"\0" * (16 * 32000))
            with (
                patch.dict(os.environ, {"ASR_MODEL_DIR": directory}, clear=True),
                patch.dict("sys.modules", {"ds_pult.discord_bot": None}),
                patch("ds_pult.__main__._build_engine") as build,
                redirect_stdout(io.StringIO()) as output,
            ):
                engine = build.return_value
                engine.feed.return_value = []
                engine.tick.return_value = [(1, "play", "это да это нет")]
                self.assertEqual(main(["--probe-wav", str(sample)]), 0)
                self.assertEqual(build.call_args.args[0].asr_backend, "gigaam")
                self.assertEqual(engine.feed.call_count, 800)
                self.assertEqual(output.getvalue(), "play: это да это нет\n")

    def test_probe_refuses_live_flag_before_reading_any_file(self):
        with (
            patch.dict(os.environ, {"DRY_RUN": "false"}, clear=True),
            patch("ds_pult.__main__._build_engine") as build,
            redirect_stderr(io.StringIO()) as output,
        ):
            self.assertEqual(main(["--probe-wav", "never-opened.wav"]), 2)
            self.assertIn("DRY_RUN=false", output.getvalue())
            build.assert_not_called()
