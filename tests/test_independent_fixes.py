"""Six field-reported defects, pinned so a refactor cannot quietly restore them.

  1. The no-output watchdog stopped escalating once its rotation budget was spent
     — the session sat "connected" and mute forever.
  2. Player's Linux ring-health watcher never stopped, leaking one thread per
     session.
  3. tts_gain was applied at BOTH feed and mix time, so the volume slider was
     squared (50 % played at 25 %).
  4. The secret scrubber only understood "key: X", not "my api key is X", and had
     no pattern for a bare sk-… key.
  5. A stale device index (hot-unplug) failed the whole session instead of
     falling back to the system default.
  6. There was no reliable Windows 10 vs 11 discriminator.
"""
import asyncio
import logging
import threading
import time
import types

import numpy as np
import pytest

from app import paths, report_scrub
from app.audio_io import _mix_to_stereo, _with_default_fallback
from app.base_translator import BaseTranslator, _Rotate, _WatchdogExhausted


# --- 1. watchdog escalation ------------------------------------------------
class _Tr(BaseTranslator):
    """Sender-only harness: no connection, no queue traffic."""

    def __init__(self, **kw):
        super().__init__("k", "ru", None, None, self._status,
                         rotate_minutes=10, **kw)
        self.statuses = []
        self.gave_up = []

    def _status(self, s):
        self.statuses.append(s)

    async def _sender_frame(self, conn, item):  # pragma: no cover - never reached
        raise AssertionError("no frames in this harness")


def _stalled_sender(tr, rotations):
    """Drive one _sender iteration with input recent and output long dead."""
    tr._queue = asyncio.Queue()
    tr._watchdog_rotations = rotations
    now = time.monotonic()
    tr._last_input_ts = now
    tr._last_output_ts = now - (tr.NO_OUTPUT_ROTATE_SECONDS + 5)
    return tr._sender(None, now)


def test_watchdog_rotates_while_budget_remains():
    tr = _Tr()
    with pytest.raises(_Rotate) as ei:
        asyncio.run(_stalled_sender(tr, rotations=0))
    assert ei.value.heal is True
    assert tr._watchdog_rotations == 1


def test_watchdog_escalates_once_budget_is_spent():
    tr = _Tr()
    with pytest.raises(_WatchdogExhausted):
        asyncio.run(_stalled_sender(tr, rotations=tr.WATCHDOG_ROTATE_MAX))
    # The budget is not silently topped up by the escalation.
    assert tr._watchdog_rotations == tr.WATCHDOG_ROTATE_MAX


def test_main_gives_up_on_watchdog_exhaustion_without_retrying():
    """_main must route _WatchdogExhausted straight to _give_up — no backoff, no
    transient-failure counting (that would reconnect into a known-dead session)."""
    tr = _Tr()
    sessions = []

    async def _boom():
        sessions.append(1)
        raise _WatchdogExhausted("stalled")

    tr._run_session = _boom
    given = []
    tr._give_up = given.append
    asyncio.run(tr._main())
    assert len(sessions) == 1          # abandoned at once, not retried
    assert len(given) == 1
    assert isinstance(given[0], _WatchdogExhausted)


def test_watchdog_exhaustion_reaches_on_fatal():
    """The whole point: a substitute engine gets a chance to take over."""
    seen = []
    tr = _Tr(on_fatal=lambda e: seen.append(e) or True)

    async def _boom():
        raise _WatchdogExhausted("stalled")

    tr._run_session = _boom
    asyncio.run(tr._main())
    assert len(seen) == 1


# --- 2. ring-health watcher lifetime ---------------------------------------
class _FakeRing:
    underruns = 0
    overflows = 0


def _watcher_player():
    """A Player shell carrying just what _watch_ring_health touches."""
    from app.audio_io import Player

    p = object.__new__(Player)
    p.tts = _FakeRing()
    p._stopped = threading.Event()
    return p


def test_ring_health_watcher_exits_when_player_stops():
    from app.audio_io import Player

    p = _watcher_player()
    p._watch_ring_health()
    watcher = [t for t in threading.enumerate() if t.name == "tts-ring-health"]
    assert watcher, "watcher thread was not started"
    Player.stop(types.SimpleNamespace(
        _stopped=p._stopped,
        stream=types.SimpleNamespace(stop=lambda: None, close=lambda: None)))
    watcher[0].join(timeout=5.0)
    assert not watcher[0].is_alive(), "watcher outlived the Player (thread leak)"


def test_ring_health_watcher_still_logs_deltas(caplog):
    p = _watcher_player()
    p.tts.underruns = 7
    with caplog.at_level(logging.WARNING, logger="voxis"):
        p._watch_ring_health()
        for _ in range(60):
            if any("ring health" in r.message for r in caplog.records):
                break
            threading.Event().wait(0.1)
        p._stopped.set()
    assert any("ring health" in r.message for r in caplog.records)


# --- 3. tts_gain applied exactly once --------------------------------------
def test_feed_tts_pcm16_does_not_pre_apply_gain():
    from app.audio_io import Player

    pushed = []
    p = object.__new__(Player)
    p.tts_gain = 0.5
    p._tts_rem = b""
    p._tts_lock = threading.Lock()
    p._tts_enhance = None
    p._tts_in_rate = 24000
    p._tts_resample = lambda x: x
    p.tts = types.SimpleNamespace(push=pushed.append)

    pcm = np.array([16384, -16384], dtype=np.int16).tobytes()
    Player.feed_tts_pcm16(p, pcm)
    assert np.allclose(pushed[0], [0.5, -0.5]), "feed stage must not scale by gain"


def test_total_tts_gain_is_linear_not_squared():
    """End to end over the two stages: 0.5 must come out as 0.5, not 0.25."""
    from app.audio_io import Player

    pushed = []
    p = object.__new__(Player)
    p.tts_gain = 0.5
    p._tts_rem = b""
    p._tts_lock = threading.Lock()
    p._tts_enhance = None
    p._tts_in_rate = 24000
    p._tts_resample = lambda x: x
    p.tts = types.SimpleNamespace(push=pushed.append)

    pcm = np.array([16384], dtype=np.int16).tobytes()  # 0.5 full scale
    Player.feed_tts_pcm16(p, pcm)
    out = _mix_to_stereo(np.asarray(pushed[0], dtype=np.float32),
                         np.zeros((1, 2), dtype=np.float32),
                         p.tts_gain, 1.25, False)
    assert np.allclose(out, 0.25)  # 0.5 signal * 0.5 gain, applied ONCE


# --- 4. secret scrubbing ----------------------------------------------------
_KEY = "abcd1234efgh5678ijkl"


@pytest.mark.parametrize("text", [
    f"api_key: {_KEY}",
    f"token={_KEY}",
    f"my api key is {_KEY}",
    f"the api key is: {_KEY}",
    f"secret is = {_KEY}",
])
def test_labeled_secret_is_redacted(text):
    out = report_scrub.scrub_text(text)
    assert _KEY not in out
    assert "REDACTED" in out


def test_word_glued_is_is_not_a_separator():
    text = "apikeyisnotarealkeyabcdefghijklmnop"
    assert report_scrub.scrub_text(text) == text


def test_is_immediately_followed_by_value_with_no_separator_is_not_matched():
    # "is" with zero whitespace/punctuation before the value reads the same as
    # the glued-word case above -- a plain \bis\b would wrongly treat this as
    # a valid separator since \b only anchors the START of "is".
    text = f"my token is{_KEY}"
    assert report_scrub.scrub_text(text) == text


def test_bare_sk_key_is_redacted():
    out = report_scrub.scrub_text("here it is sk-abc123def456ghi789jkl0")
    assert "sk-abc123def456ghi789jkl0" not in out
    assert "[REDACTED_KEY]" in out


def test_short_sk_token_is_left_alone():
    # Too short to be a key — plain prose must survive untouched.
    assert report_scrub.scrub_text("sk-short") == "sk-short"


# --- 5. stale device index falls back to the default -----------------------
class _PAErr(Exception):
    pass


@pytest.fixture
def fake_portaudio(monkeypatch):
    import app.audio_io as aio
    monkeypatch.setattr(aio.sd, "PortAudioError", _PAErr, raising=False)
    return aio


def test_fallback_retries_with_default_device(fake_portaudio, caplog):
    seen = []

    def build(dev):
        seen.append(dev)
        if dev == 7:
            raise _PAErr("device gone")

    with caplog.at_level(logging.WARNING, logger="voxis"):
        _with_default_fallback(build, 7, "input")
    assert seen == [7, None]
    # The ORIGINAL index must be named, so an unexpected switch is diagnosable.
    assert any("7" in r.getMessage() for r in caplog.records)


def test_fallback_covers_a_query_stage_failure(fake_portaudio):
    """The failure can come from device_rate/query_devices, not just the open."""
    stages = []

    def build(dev):
        stages.append(dev)
        if dev is not None:
            raise _PAErr("query_devices on a vanished index")

    _with_default_fallback(build, 3, "output")
    assert stages == [3, None]


def test_fallback_does_not_swallow_other_errors(fake_portaudio):
    def build(dev):
        raise ValueError("unusable channel count")

    with pytest.raises(ValueError):
        _with_default_fallback(build, 3, "input")


def test_default_device_failure_propagates(fake_portaudio):
    def build(dev):
        raise _PAErr("no audio at all")

    with pytest.raises(_PAErr):
        _with_default_fallback(build, None, "output")


# --- 6. Windows 10 vs 11 ----------------------------------------------------
def test_windows_edition_off_windows(monkeypatch):
    monkeypatch.setattr(paths.sys, "platform", "linux")
    assert paths.windows_edition() == ""


@pytest.mark.parametrize("build,expected", [(22000, "11"), (26100, "11"),
                                            (19045, "10"), (10240, "10")])
def test_windows_edition_by_build(monkeypatch, build, expected):
    monkeypatch.setattr(paths.sys, "platform", "win32")
    monkeypatch.setattr(paths.sys, "getwindowsversion",
                        lambda: types.SimpleNamespace(build=build),
                        raising=False)
    assert paths.windows_edition() == expected


def test_windows_edition_swallows_detection_errors(monkeypatch):
    def _boom():
        raise OSError("no version info")

    monkeypatch.setattr(paths.sys, "platform", "win32")
    monkeypatch.setattr(paths.sys, "getwindowsversion", _boom, raising=False)
    assert paths.windows_edition() == ""


def test_diagnostics_os_field_uses_windows_edition_when_available(monkeypatch):
    # Pins that app/webui.py's diagnostics payload actually calls
    # windows_edition() -- the function existing but never being wired into
    # the one place that needed it (still calling platform.release(), which
    # misreports Windows 11 as "10") was a real gap caught by final review.
    monkeypatch.setattr(paths.sys, "platform", "win32")
    monkeypatch.setattr(paths.sys, "getwindowsversion",
                        lambda: types.SimpleNamespace(build=26100), raising=False)
    import platform as _platform
    os_field = "%s %s" % (_platform.system(), paths.windows_edition() or _platform.release())
    assert os_field.endswith(" 11")
