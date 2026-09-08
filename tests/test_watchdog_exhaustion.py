"""No-output self-heal watchdog: escalation once the rotation budget is spent.

Before this existed, a translator that stayed connected with recent input but
no output kept rotating up to WATCHDOG_ROTATE_MAX times and then just stopped
rotating — the session sat "connected" but silently dead until the user
noticed and restarted it. _sender now raises _WatchdogExhausted instead, and
_main's exception handler routes that straight through _give_up (same as a
terminal error), so a substitute engine gets a chance.
"""
import asyncio
import time

import pytest

from app.base_translator import BaseTranslator, _Rotate, _WatchdogExhausted
from app.qwen_translator import _TERMINAL_PHRASES


class _Dummy(BaseTranslator):
    TERMINAL_PHRASES = _TERMINAL_PHRASES

    def __init__(self, on_status, on_fatal=None):
        super().__init__("k", "en", lambda *a: None, lambda *a: None, on_status,
                         rotate_minutes=60, name="dummy", on_fatal=on_fatal)

    async def _connect(self):
        pass

    async def _open_session(self, conn):
        pass

    async def _run_session(self):
        return False


def test_watchdog_rotates_up_to_the_budget_then_escalates():
    """Each stall past NO_OUTPUT_ROTATE_SECONDS consumes one rotation; once
    WATCHDOG_ROTATE_MAX is spent and output is still absent, the sender must
    raise _WatchdogExhausted instead of continuing to sit connected-but-dead."""
    d = _Dummy(lambda *a, **k: None)
    now = time.monotonic()
    started = now - d.NO_OUTPUT_ROTATE_SECONDS - 1
    d._last_input_ts = now
    d._last_output_ts = 0.0  # never produced output — "time alive" must not excuse this

    for i in range(d.WATCHDOG_ROTATE_MAX):
        with pytest.raises(_Rotate) as exc_info:
            asyncio.run(d._sender(conn=None, started=started))
        assert exc_info.value.heal is True
        assert d._watchdog_rotations == i + 1
        # A rotation restarts the session clock; input stays "recent" and output
        # still never arrived, so the next call sees the same stalled condition.
        started = time.monotonic() - d.NO_OUTPUT_ROTATE_SECONDS - 1
        d._last_input_ts = time.monotonic()

    # Budget spent, stream still silent: escalate instead of rotating again.
    with pytest.raises(_WatchdogExhausted):
        asyncio.run(d._sender(conn=None, started=started))


def test_give_up_stays_silent_when_on_fatal_handles_it():
    """_give_up in isolation: a successful substitution must not show the
    user a connection error. (Does not exercise _main's routing — see
    test_main_routes_watchdog_exhaustion_through_give_up for that.)"""
    statuses = []
    d = _Dummy(statuses.append, on_fatal=lambda e: True)
    d._give_up(_WatchdogExhausted("no output 30s after last input, 3/3 rotations"))
    # on_fatal handled it (substitute engine took over) — no status shown.
    assert statuses == []


class _WatchdogExhaustedOnFirstSession(_Dummy):
    """Real _main() drive: _run_session raises _WatchdogExhausted immediately,
    as if _sender had hit it. Pins that _main's exception handler recognizes
    the type and routes it through _give_up on the FIRST failure — not after
    MAX_TRANSIENT_FAILURES retries, which is what a regression to generic
    exception handling would produce instead."""

    async def _run_session(self):
        raise _WatchdogExhausted("no output 30s after last input, 3/3 rotations")


def test_main_routes_watchdog_exhaustion_through_give_up():
    statuses = []
    fatal_calls = []

    def on_fatal(e):
        fatal_calls.append(e)
        return True  # substitution "succeeds" — _main must stop looping

    d = _WatchdogExhaustedOnFirstSession(statuses.append, on_fatal=on_fatal)
    d._loop = asyncio.new_event_loop()
    asyncio.set_event_loop(d._loop)
    d._queue = asyncio.Queue()
    try:
        d._loop.run_until_complete(
            asyncio.wait_for(d._main(), timeout=5))
    finally:
        d._loop.close()

    assert len(fatal_calls) == 1
    assert isinstance(fatal_calls[0], _WatchdogExhausted)
    # on_fatal handled it — no generic "connection error" status, and _main
    # must not have treated this as a transient failure worth retrying.
    assert statuses == []


def test_watchdog_exhaustion_surfaces_when_unhandled():
    statuses = []
    d = _Dummy(statuses.append, on_fatal=None)
    d._give_up(_WatchdogExhausted("no output 30s after last input, 3/3 rotations"))
    assert len(statuses) == 1


def test_fresh_output_refills_the_rotation_budget():
    """Recent output resets the counter — a session that recovers on its own
    must not carry a grudge into the next unrelated stall."""
    d = _Dummy(lambda *a, **k: None)
    d._watchdog_rotations = d.WATCHDOG_ROTATE_MAX
    d._queue = asyncio.Queue()  # normally set up by run(); _sender needs it directly
    now = time.monotonic()
    d._last_input_ts = now
    d._last_output_ts = now  # output just arrived — well under NO_OUTPUT_WARN_SECONDS
    started = now - 1

    # elapsed(1s) is far below rotate_seconds/HARD_ROTATE_SECONDS, and the queue
    # get() will time out after 0.5s and loop back — so drive one iteration by
    # racing the loop against a short overall deadline and expect no exception.
    async def _one_pass():
        task = asyncio.ensure_future(d._sender(conn=None, started=started))
        await asyncio.sleep(0.6)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(_one_pass())
    assert d._watchdog_rotations == 0
