import os

from radar_products.version import get_version


def test_version_prefers_env(monkeypatch):
    monkeypatch.setenv("PLOTTER_VERSION", "test-1.2.3")
    assert get_version() == "test-1.2.3"


def test_version_is_nonempty():
    os.environ.pop("PLOTTER_VERSION", None)
    assert get_version()
