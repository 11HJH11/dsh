from __future__ import annotations

import pytest

from dsh.browser_runtime import BrowserRenderer, browser_headless


def test_browser_headless_defaults_true(monkeypatch):
    monkeypatch.delenv("DSH_BROWSER_HEADLESS", raising=False)
    assert browser_headless() is True


@pytest.mark.parametrize("value", ["0", "false", "FALSE", "no", "off"])
def test_browser_headless_explicit_off(monkeypatch, value):
    monkeypatch.setenv("DSH_BROWSER_HEADLESS", value)
    assert browser_headless() is False


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", "unexpected"])
def test_browser_headless_other_values_stay_on(monkeypatch, value):
    monkeypatch.setenv("DSH_BROWSER_HEADLESS", value)
    assert browser_headless() is True


def test_renderer_constructor_reads_env_when_headless_omitted(monkeypatch, tmp_path):
    monkeypatch.setenv("DSH_BROWSER_HEADLESS", "0")
    renderer = BrowserRenderer(user_data_dir=tmp_path)
    try:
        assert renderer._headless is False
    finally:
        renderer.close()


def test_renderer_explicit_headless_overrides_env(monkeypatch, tmp_path):
    monkeypatch.setenv("DSH_BROWSER_HEADLESS", "0")
    renderer = BrowserRenderer(user_data_dir=tmp_path, headless=True)
    try:
        assert renderer._headless is True
    finally:
        renderer.close()
