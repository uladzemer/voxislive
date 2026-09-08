"""Hot-unplug / stale device index: resolving and opening a stream against a
device that just disappeared must fall back to the system default (None)
instead of leaving Capture/Player construction to raise and abort the
session.

PortAudio actually raises at device_rate()/query_devices() time for a stale
index -- NOT at InputStream()/OutputStream() construction, which never gets
reached for that case. A prior version of this fallback only guarded the
stream-open call and was verified (by a fresh-context review) to leave the
real hot-unplug case unhandled; test_*_stale_index_at_query_time below covers
that actual failure point, and test_*_falls_back_to_default_device_on_port_
audio_error covers the narrower race where the query still succeeds but the
device vanishes before the stream itself opens.
"""
import pytest

from app import audio_io


class _RaisingThenOkStream:
    """Raises PortAudioError on the first construction attempt (the stale
    device index) and succeeds on the retry (device=None)."""
    attempts = []

    def __init__(self, *, device, **kwargs):
        type(self).attempts.append(device)
        if device is not None:
            raise audio_io.sd.PortAudioError("Invalid device")


@pytest.fixture(autouse=True)
def _reset_attempts():
    _RaisingThenOkStream.attempts = []
    yield


def test_capture_falls_back_when_stale_index_fails_at_query_time(monkeypatch):
    """The actual hot-unplug failure point: device_rate()/query_devices()
    raise for the vanished index, before InputStream() is ever called."""
    calls = []

    def _device_rate(device, kind):
        calls.append(device)
        if device is not None:
            raise audio_io.sd.PortAudioError("Invalid device")
        return 16000

    def _query_devices(device=None):
        calls.append(device)
        if device == 987654:  # only the stale index is gone; the default (0) works
            raise audio_io.sd.PortAudioError("Invalid device")
        return {"max_input_channels": 1}

    monkeypatch.setattr(audio_io, "device_rate", _device_rate)
    monkeypatch.setattr(audio_io.sd, "query_devices", _query_devices)
    monkeypatch.setattr(audio_io.sd, "default", type("D", (), {"device": [0, 0]}))
    monkeypatch.setattr(audio_io.sd, "InputStream", _RaisingThenOkStream)

    cap = audio_io.Capture(device=987654, on_chunk=lambda *a: None)

    # device_rate/query_devices were retried with device=None after the stale
    # index failed, and the stream itself opened straight away (no retry
    # needed there since the resolved device is already valid).
    assert 987654 in calls
    assert cap.rate == 16000
    assert isinstance(cap.stream, _RaisingThenOkStream)
    assert _RaisingThenOkStream.attempts == [None]


def test_player_falls_back_when_stale_index_fails_at_query_time(monkeypatch):
    calls = []

    def _device_rate(device, kind):
        calls.append(device)
        if device is not None:
            raise audio_io.sd.PortAudioError("Invalid device")
        return 48000

    monkeypatch.setattr(audio_io, "device_rate", _device_rate)
    monkeypatch.setattr(audio_io.sd, "OutputStream", _RaisingThenOkStream)

    player = audio_io.Player(device=987654)
    player._health_stop.set()  # no ring-health watcher needed for this check

    assert 987654 in calls
    assert player.rate == 48000
    assert isinstance(player.stream, _RaisingThenOkStream)
    assert _RaisingThenOkStream.attempts == [None]


def test_capture_falls_back_to_default_device_on_port_audio_error(monkeypatch):
    """Narrower race: the query still succeeds (device still enumerable) but
    the device vanishes before the stream itself opens."""
    monkeypatch.setattr(audio_io, "device_rate", lambda device, kind: 16000)
    monkeypatch.setattr(audio_io.sd, "query_devices",
                         lambda device: {"max_input_channels": 1})
    monkeypatch.setattr(audio_io.sd, "InputStream", _RaisingThenOkStream)

    cap = audio_io.Capture(device=987654, on_chunk=lambda *a: None)

    assert _RaisingThenOkStream.attempts == [987654, None]
    assert isinstance(cap.stream, _RaisingThenOkStream)


def test_player_falls_back_to_default_device_on_port_audio_error(monkeypatch):
    monkeypatch.setattr(audio_io, "device_rate", lambda device, kind: 48000)
    monkeypatch.setattr(audio_io.sd, "OutputStream", _RaisingThenOkStream)

    player = audio_io.Player(device=987654)
    player._health_stop.set()  # no ring-health watcher needed for this check

    assert _RaisingThenOkStream.attempts == [987654, None]
    assert isinstance(player.stream, _RaisingThenOkStream)


def test_capture_does_not_swallow_other_errors(monkeypatch):
    """Only PortAudioError triggers the device=None retry — any other
    construction failure must still propagate."""
    monkeypatch.setattr(audio_io, "device_rate", lambda device, kind: 16000)
    monkeypatch.setattr(audio_io.sd, "query_devices",
                         lambda device: {"max_input_channels": 1})

    class _Raising:
        def __init__(self, *a, **k):
            raise ValueError("not a PortAudioError")

    monkeypatch.setattr(audio_io.sd, "InputStream", _Raising)

    with pytest.raises(ValueError):
        audio_io.Capture(device=1, on_chunk=lambda *a: None)
