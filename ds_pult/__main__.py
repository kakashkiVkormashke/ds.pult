"""Запуск голосового пульта."""

import argparse
import logging
import os
from pathlib import Path
import sys
import wave

from .config import Config


def _model_exists(path: Path) -> bool:
    return (path / "am" / "final.mdl").is_file() and (path / "conf" / "model.conf").is_file()


def _probe_wav(path: Path) -> int:
    """Feed a local sample through the same command recognizer, offline."""
    from .recognizer import SpeechEngine

    model = Path(os.environ.get("VOSK_MODEL_DIR", "models/vosk-model-small-ru-0.22"))
    if not _model_exists(model):
        print("Укажите распакованную модель Vosk в VOSK_MODEL_DIR.", file=sys.stderr)
        return 2
    try:
        with wave.open(str(path), "rb") as wav:
            if (
                wav.getnchannels() != 1
                or wav.getsampwidth() != 2
                or wav.getframerate() != 16000
                or wav.getcomptype() != "NONE"
                or not 1 <= wav.getnframes() <= 15 * 16000
            ):
                print("Нужен PCM WAV: 16 кГц, моно, 16 бит, до 15 секунд.", file=sys.stderr)
                return 2
            now = 0.0
            engine = SpeechEngine(model, _clock=lambda: now)
            events = []
            while chunk := wav.readframes(320):
                events.extend(engine.feed(1, chunk))
                now += len(chunk) / 32000
            now += 1.0
            events.extend(engine.tick())
    except (OSError, EOFError, ValueError, RuntimeError, wave.Error):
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

    model = Path(config.model_dir)
    if not _model_exists(model):
        print("Модель Vosk не найдена. Укажите распакованный каталог в VOSK_MODEL_DIR.", file=sys.stderr)
        return 2

    if args.check_config:
        print("Настройки и файлы модели найдены. Подключение к Discord не выполнялось.")
        return 0

    from .discord_bot import run
    from .recognizer import SpeechEngine

    engine = SpeechEngine(model)
    run(config, engine)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
