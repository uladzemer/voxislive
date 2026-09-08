"""windows_edition(): derived from the build number, not platform.release() —
Windows 11 still self-reports release "10" on some Python builds, so the
build number is the only reliable signal.
"""
from unittest.mock import MagicMock

from app import paths


def test_non_windows_returns_empty(monkeypatch):
    monkeypatch.setattr(paths.sys, "platform", "linux")
    assert paths.windows_edition() == ""


def test_windows_11_build_number(monkeypatch):
    monkeypatch.setattr(paths.sys, "platform", "win32")
    monkeypatch.setattr(paths.sys, "getwindowsversion",
                         lambda: MagicMock(build=22631), raising=False)
    assert paths.windows_edition() == "11"


def test_windows_10_build_number(monkeypatch):
    monkeypatch.setattr(paths.sys, "platform", "win32")
    monkeypatch.setattr(paths.sys, "getwindowsversion",
                         lambda: MagicMock(build=19045), raising=False)
    assert paths.windows_edition() == "10"


def test_windows_11_boundary_build_22000(monkeypatch):
    monkeypatch.setattr(paths.sys, "platform", "win32")
    monkeypatch.setattr(paths.sys, "getwindowsversion",
                         lambda: MagicMock(build=22000), raising=False)
    assert paths.windows_edition() == "11"


def test_detection_failure_returns_empty(monkeypatch):
    monkeypatch.setattr(paths.sys, "platform", "win32")

    def _raise():
        raise AttributeError("no such API")

    monkeypatch.setattr(paths.sys, "getwindowsversion", _raise, raising=False)
    assert paths.windows_edition() == ""
