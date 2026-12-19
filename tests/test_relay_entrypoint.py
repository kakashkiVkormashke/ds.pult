"""Cloud-safe CLI smoke: local synthetic PCM, no model weights or network."""
import asyncio
import logging
import os
import runpy
import socket
import struct
import sys
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pytest

discord = pytest.importorskip("discord")

from ds_pult import config, gigaam
from ds_pult.protocol import decode_relay


GUILD, ROOM, HUMAN, MUZON, ROLE = range(8012345670, 8012345675)
TOKEN = "fixture-entrypoint-token-not-a-credential"
TITLE = "лунный ёж офлайн"
SDK_PRIVATE = "fixture-sdk-sensitive-payload"
SDK_LOGGERS = (
    "discord", "discord.client", "discord.gateway", "discord.http", "discord.opus",
    "discord.voice", "discord.voice.gateway", "discord.voice.client",
)


def fixture_env(tmp_path, live, follow=False):
    for filename in gigaam.MODEL_FILES:
        (tmp_path / filename).touch()
    values = {
        "DISCORD_TOKEN": TOKEN,
        "PULT_BOT_ID": str(config.TRUSTED_PULT_BOT_ID),
        "MUZON_BOT_ID": str(MUZON),
        "DISCORD_GUILD_ID": str(GUILD),
        "REQUEST_CHANNEL_ID": str(config.MUZON_REQUEST_CHANNEL_ID),
        "ALLOWED_VOICE_CHANNEL_IDS": str(ROOM),
        "CONSENT_ROLE_NAME": "Чупеп",
        "ASR_MODEL_DIR": str(tmp_path),
    }
    if live:
        values["DRY_RUN"] = "false"
    if follow:
        values.update(FOLLOW_MUZON="true", ALLOWED_VOICE_CHANNEL_IDS="")
    return values


def run_module(monkeypatch, tmp_path, *, live, follow=False):
    monkeypatch.setattr(sys, "argv", ["ds_pult"])
    loggers = [logging.getLogger(name) for name in SDK_LOGGERS]
    states = [(logger, logger.level, logger.propagate, logger.handlers[:]) for logger in loggers]
    with patch.dict(os.environ, fixture_env(tmp_path, live, follow), clear=True):
        try:
            with pytest.raises(SystemExit) as result, warnings.catch_warnings():
                # test_preview_cli may already have imported ds_pult.__main__.
                warnings.filterwarnings("ignore", message=r"'ds_pult\.__main__' found in sys.modules.*",
                                        category=RuntimeWarning)
                runpy.run_module("ds_pult", run_name="__main__")
            return result.value.code
        finally:
            for logger, level, propagate, handlers in states:
                logger.setLevel(level)
                logger.propagate = propagate
                logger.handlers[:] = handlers


class VoiceTransport:
    def __init__(self, room):
        self.channel = room
        self.sink = None

    def is_connected(self):
        return True

    def is_dave_connection(self):
        return True

    def is_recording(self):
        return self.sink is not None

    def start_recording(self, sink):
        self.sink = sink

    def stop_recording(self):
        self.sink = None

    async def disconnect(self, *, force):
        assert force
        self.stop_recording()


class VoiceRoom:
    def __init__(self, client, guild, members):
        self.id = ROOM
        self.guild = guild
        self.client = client
        self.voice_states = {
            member.id: SimpleNamespace(channel=self, deaf=False, self_deaf=False)
            for member in members
        }

    async def connect(self, *, cls, timeout):
        assert issubclass(cls, discord.voice.VoiceClient)
        assert timeout > 0
        self.guild.voice_client = VoiceTransport(self)
        self.client._connection._add_voice_client(self.guild.id, self.guild.voice_client)
        return self.guild.voice_client


class TextReceiver:
    def __init__(self, guild, human):
        self.guild = guild
        self.id = config.MUZON_REQUEST_CHANNEL_ID
        self.type = discord.ChannelType.text
        self.human = human
        self.seen = []

    def permissions_for(self, member):
        assert member == self.guild.me
        return SimpleNamespace(view_channel=True, send_messages=True, embed_links=True)

    async def send(self, content, *, embed, allowed_mentions, nonce, enforce_nonce):
        packet = decode_relay(content, embed.footer.text)
        assert allowed_mentions.to_dict() == {"parse": []}
        assert enforce_nonce and nonce == packet.nonce
        assert (packet.guild_id, packet.voice_channel_id, packet.user_id) == (GUILD, ROOM, self.human.id)
        self.seen.append((content, packet.command, packet.query, nonce))


def block_network(monkeypatch):
    attempted = []

    def blocked(*_args, **_kwargs):
        attempted.append(True)
        raise AssertionError("This CLI smoke must stay offline")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(discord.http.HTTPClient, "request", blocked)
    return attempted


@pytest.mark.parametrize(("live", "follow"), [(False, False), (True, False), (True, True)],
                         ids=["default-preview", "explicit-fixed-live", "explicit-open-follow-live"])
def test_module_launch_feeds_ready_listener_and_routes_one_play(
    monkeypatch, tmp_path, caplog, capsys, live, follow,
):
    attempted = block_network(monkeypatch)
    caplog.set_level(logging.DEBUG)
    decoded = []
    observed = []

    class LocalDecoder:
        def __init__(self, location, *, cpu_threads):
            assert location == tmp_path
            assert cpu_threads == 2

        def __call__(self, pcm, armed):
            assert not armed and len(pcm) >= 4000
            decoded.append(True)
            phrase = f"чупеп включи {TITLE}"
            return {"text": phrase, "result": [{"word": word, "conf": .99} for word in phrase.split()]}

    async def run_offline(client, token):
        assert token == TOKEN and client.config.dry_run is not live
        role = SimpleNamespace(id=ROLE, name="Чупеп", managed=False)
        bot = SimpleNamespace(id=config.TRUSTED_PULT_BOT_ID, bot=True, roles=[])
        muzon = SimpleNamespace(id=MUZON, bot=True, roles=[])
        human = SimpleNamespace(id=HUMAN, bot=False, roles=[role])
        members = {member.id: member for member in (bot, muzon, human)}
        fetched = []

        async def fetch_member(user_id):
            fetched.append(user_id)
            return members[user_id]

        guild = SimpleNamespace(id=GUILD, unavailable=False, me=bot, roles=[role],
                                voice_client=None, get_member=members.get, fetch_member=fetch_member)
        room = VoiceRoom(client, guild, members.values())
        receiver = TextReceiver(guild, human)
        guild.voice_channels = [room]
        channels = {receiver.id: receiver, room.id: room}
        guild.get_channel = channels.get
        guild._voice_state_for = room.voice_states.get
        assert client.config.follow_muzon is follow
        if follow:
            assert not client.config.voice_channel_ids
        client._connection.user = bot
        client._connection._add_guild(guild)
        for name in SDK_LOGGERS:
            logging.getLogger(name).warning(SDK_PRIVATE)
        try:
            # This is the same transition as Pycord's completed-guild READY.
            client._connection.call_handlers("ready")
            client.dispatch("ready")
            async with asyncio.timeout(4):
                while guild.voice_client is None or guild.voice_client.sink is None:
                    await asyncio.sleep(.01)
            assert fetched == [HUMAN]
            packet = SimpleNamespace(pcm=struct.pack("<h", 1700) * 1920)
            for _ in range(10):
                await asyncio.to_thread(guild.voice_client.sink.write, packet, human)
                await asyncio.sleep(.02)
            # Let the real intake, recognition and send tasks pick it up after silence.
            stats = client._pipeline_diag
            async with asyncio.timeout(4):
                while not stats["relay_preview"] and not stats["send_accepted"]:
                    await asyncio.sleep(.01)
            observed.append((stats.copy(), receiver.seen[:]))

            # An SDK-handled event failure must not emit the original body or traceback.
            class FailedEventMember:
                @property
                def guild(self):
                    raise RuntimeError(SDK_PRIVATE)

            state = room.voice_states[HUMAN]
            client.dispatch("voice_state_update", FailedEventMember(), state, state)
            async with asyncio.timeout(4):
                while not client.is_closed():
                    await asyncio.sleep(.01)
        finally:
            await client.close()

    def fake_run(client, token):
        client.loop.run_until_complete(run_offline(client, token))

    monkeypatch.setattr(gigaam, "GigaAMDecoder", LocalDecoder)
    monkeypatch.setattr(discord, "VoiceChannel", VoiceRoom)
    monkeypatch.setattr(discord, "TextChannel", TextReceiver)
    monkeypatch.setattr(discord.Client, "run", fake_run)
    with asyncio.Runner() as runner:
        # Seed the same loop that the SDK would create in a fresh CLI process.
        runner.get_loop()
        assert run_module(monkeypatch, tmp_path, live=live, follow=follow) == 0
    assert attempted == [] and decoded == [True]
    [(counts, messages)] = observed
    assert "Unhandled Discord event; closing the remote." in caplog.text
    protected = [TOKEN, TITLE, SDK_PRIVATE, str(HUMAN), str(GUILD), str(ROOM),
                 str(config.TRUSTED_PULT_BOT_ID), str(config.MUZON_REQUEST_CHANNEL_ID)]
    if live:
        [(content, action, query, nonce)] = messages
        assert (content, action, query) == (TITLE, "play", TITLE)
        assert counts["send_attempt"] == counts["send_accepted"] == 1
        assert counts["relay_preview"] == 0
        assert "action=play stage=send_accepted" in caplog.text
        protected.append(nonce)
    else:
        assert messages == [] and counts["send_attempt"] == 0 and counts["relay_preview"] == 1
        assert "Preview: recognized play; no Discord message sent." in caplog.text
    captured = capsys.readouterr()
    assert not any(value in caplog.text + captured.out + captured.err for value in protected)


def test_module_startup_http_error_reports_only_a_fixed_message(
    monkeypatch, tmp_path, caplog, capsys,
):
    attempted = block_network(monkeypatch)
    monkeypatch.setattr(gigaam, "GigaAMDecoder",
                        lambda location, *, cpu_threads: lambda _pcm, _armed: {})

    def fake_run(client, token):
        assert token == TOKEN
        response = SimpleNamespace(status=503, reason="fixture")
        raise discord.HTTPException(response, {"message": SDK_PRIVATE + " " + token, "code": 0})

    monkeypatch.setattr(discord.Client, "run", fake_run)
    with asyncio.Runner() as runner:
        runner.get_loop()
        assert run_module(monkeypatch, tmp_path, live=True) == 2

    assert attempted == []
    captured = capsys.readouterr()
    assert "Не удалось запустить Discord-клиент" in captured.err
    emitted = caplog.text + captured.err + captured.out
    assert not any(value in emitted for value in (TOKEN, SDK_PRIVATE, "Traceback"))
