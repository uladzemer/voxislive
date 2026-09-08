"""Hot-unplug / stale device index: opening a stream against a device that
just disappeared must fall back to the system default (device=None) instead
of leaving Capture/Player construction to raise and abort the session.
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


def test_capture_falls_back_to_default_device_on_port_audio_error(monkeypatch):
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
