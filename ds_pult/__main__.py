"""Запуск голосового пульта."""

import argparse
import logging
from pathlib import Path
import sys
import wave

from .config import Config, SpeechSettings


def _model_exists(settings: SpeechSettings | Config) -> bool:
    names = {
        "gigaam": ("config.json", "v3_vocab.txt", "v3_ctc.int8.onnx"),
        "vosk": ("am/final.mdl", "conf/model.conf"),
    }
    return all((settings.model_dir / name).is_file() for name in names[settings.asr_backend])


def _build_engine(settings: SpeechSettings | Config, *, clock=None):
    from .recognizer import SpeechEngine

    options = {} if clock is None else {"_clock": clock}
    if settings.asr_backend == "gigaam":
        from .gigaam import GigaAMDecoder

        return SpeechEngine(
            settings.model_dir,
            wake_phrase="чупеп",
            decoder=GigaAMDecoder(settings.model_dir, cpu_threads=2),
            rms_floor=85,
            _gigaam_whole_skip_aliases=True,
            **options,
        )
    # An explicit comparison mode, not a silent fallback and not the new wake word.
    return SpeechEngine(settings.model_dir, wake_phrase="музон слушай", **options)


def _probe_wav(path: Path) -> int:
    """Feed a local sample through the same command recognizer, offline."""
    try:
        settings = SpeechSettings.for_probe()
    except ValueError as error:
        print(f"Ошибка настройки: {error}", file=sys.stderr)
        return 2
    if not _model_exists(settings):
        print("Модель распознавания не найдена. Проверьте ASR_MODEL_DIR.", file=sys.stderr)
        return 2
    try:
        with wave.open(str(path), "rb") as wav:
            if (
                wav.getnchannels() != 1
                or wav.getsampwidth() != 2
                or wav.getframerate() != 16000
                or wav.getcomptype() != "NONE"
                or not 1 <= wav.getnframes() <= 60 * 16000
            ):
                print("Нужен PCM WAV: 16 кГц, моно, 16 бит, до 60 секунд.", file=sys.stderr)
                return 2
            now = 0.0
            engine = _build_engine(settings, clock=lambda: now)
            events = []
            while chunk := wav.readframes(320):
                events.extend(engine.feed(1, chunk))
                now += len(chunk) / 32000
            now += 1.0
            events.extend(engine.tick())
    except (OSError, EOFError, ImportError, ValueError, RuntimeError, wave.Error):
        print("Не удалось прочитать WAV или загрузить локальную модель.", file=sys.stderr)
        return 2
    for _user, command, title in events:
        print(command if title is None else f"{command}: {title}")
    if not events:
        print("Команда не распознана или отклонена.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Голосовой пульт для Музона")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check-config", action="store_true",
                        help="проверить локальные настройки без подключения к Discord")
    options.add_argument("--probe-wav", type=Path,
                         help="проверить запись своего голоса локально, без Discord")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.probe_wav is not None:
        return _probe_wav(args.probe_wav)

    try:
        config = Config.from_env()
    except ValueError as error:
        print(f"Ошибка настройки: {error}", file=sys.stderr)
        return 2

    if not _model_exists(config):
        print("Модель распознавания не найдена. Проверьте ASR_MODEL_DIR.", file=sys.stderr)
        return 2

    if args.check_config:
        mode = "dry-run (без отправки)" if config.dry_run else "live (отправка разрешена)"
        print(f"Настройки и файлы модели проверены: {config.asr_backend}, {mode}. "
              "Discord не подключён; сообщение не отправлялось.")
        return 0

    from .discord_bot import run
    try:
        engine = _build_engine(config)
    except (OSError, ImportError, ValueError, RuntimeError):
        print("Не удалось загрузить локальную модель распознавания.", file=sys.stderr)
        return 2
    try:
        run(config, engine)
    except Exception:
        # A failed Discord login/HTTP exception may contain a private body.
        print("Не удалось запустить Discord-клиент. Проверьте конфигурацию и доступ к Discord.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
