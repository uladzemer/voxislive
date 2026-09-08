"""Player lifecycle: the ring-health watcher thread must not leak, and
tts_gain must be applied exactly once (not squared between feed and mix).

Both regressions were silent: the thread leak only showed up as one more
"tts-ring-health" thread per session start (Linux only), and the gain
double-apply only showed up as a volume slider that played quieter than its
displayed percentage. Neither has a natural assertion point in integration
tests, so these pin the mechanism directly.
"""
import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from app import audio_io


class _FakeStream:
    def __init__(self, *a, **k):
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


@pytest.fixture
def player(monkeypatch):
    monkeypatch.setattr(audio_io, "device_rate", lambda device, kind: 48000)
    monkeypatch.setattr(audio_io.sd, "OutputStream", _FakeStream)
    # __init__ only auto-starts the ring-health watcher on Linux. Pin the
    # platform so the fixture behaves identically everywhere -- otherwise a
    # test that also calls _watch_ring_health() directly would spawn a SECOND
    # same-named thread on a real Linux runner, and threading.enumerate()
    # lookups by name could pick up either one.
    monkeypatch.setattr(audio_io.sys, "platform", "win32")
    p = audio_io.Player(device=None)
    yield p
    # Always release the watcher thread even if a test forgets, so a failure
    # doesn't leak a real background thread into the rest of the suite.
    p._health_stop.set()


def test_stop_releases_the_real_ring_health_watcher(player):
    """stop() must signal _health_stop so the REAL _watch_ring_health poll
    loop exits — before this fix the loop was a bare `while True` with no
    exit, so every session start leaked one more thread forever. Calls the
    actual method (not a stand-in) so a regression to the old `while True`,
    or to a different/renamed stop signal, would make this test hang/fail."""
    before = {t.ident for t in threading.enumerate()}
    player._watch_ring_health()  # normally gated to Linux in __init__; call directly
    # _health_stop.wait(2.0) is the real poll cadence -- give it real margin.
    time.sleep(0.05)  # let the thread actually start and enter its first wait
    # Identify the watcher by which thread newly appeared, not by name alone --
    # the fixture pins platform to "win32" so __init__ never starts one of its
    # own, but naming this way instead of matching one candidate keeps the
    # test correct even if that assumption ever changes.
    started = [t for t in threading.enumerate()
              if t.ident not in before and t.name == "tts-ring-health"]
    assert len(started) == 1, "expected exactly one new tts-ring-health thread"
    watcher = started[0]

    player.stop()

    deadline = time.monotonic() + 3.0
    watcher.join(timeout=max(0.1, deadline - time.monotonic()))
    assert not watcher.is_alive(), "the watcher thread did not exit after stop()"


def test_health_stop_event_exists_and_is_unset_initially(player):
    assert isinstance(player._health_stop, threading.Event)
    assert not player._health_stop.is_set()


def test_feed_tts_pcm16_does_not_apply_gain_at_feed_time(player):
    """tts_gain must be applied exactly once, in the output mix — not again
    at feed time. Applying it twice squares the user's volume slider (50%
    played at -12 dB instead of -6 dB)."""
    player.tts_gain = 0.5
    player.tts = MagicMock()
    player._tts_resample = lambda x: x
    player._tts_enhance = None

    pcm = (np.ones(10, dtype=np.float32) * 16000).astype(np.int16).tobytes()
    player.feed_tts_pcm16(pcm)

    pushed = player.tts.push.call_args[0][0]
    original = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    # Fed value must equal the raw decoded PCM, unscaled by tts_gain — the
    # bug this guards against multiplied by tts_gain here too.
    np.testing.assert_allclose(pushed, original, atol=1e-6)
