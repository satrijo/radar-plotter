import os

from radar_products.version import get_version


def test_version_prefers_env(monkeypatch):
    monkeypatch.setenv("PLOTTER_VERSION", "test-1.2.3")
    assert get_version() == "test-1.2.3"


def test_version_is_nonempty():
    os.environ.pop("PLOTTER_VERSION", None)
    assert get_version()


def test_version_ignores_unknown_env(monkeypatch):
    # 9 Dec 2026: image 61bfddb was built without --build-arg GIT_COMMIT,
    # so PLOTTER_VERSION was baked as "unknown" and six panels stamped it.
    monkeypatch.setenv("PLOTTER_VERSION", "unknown")
    assert get_version() != "unknown"
    assert get_version()


def test_version_ignores_unknown_env_case_insensitive(monkeypatch):
    monkeypatch.setenv("PLOTTER_VERSION", "Unknown")
    assert get_version() != "Unknown"
