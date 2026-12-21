"""Offline unit tests for browser_headless config and launch behavior."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

_prev_docker = os.environ.get("DOCKER_CONTAINER")
_prev_allow = os.environ.get("ALLOW_DOCKER_HEADED_CAPTCHA")
os.environ["DOCKER_CONTAINER"] = "1"
os.environ.pop("ALLOW_DOCKER_HEADED_CAPTCHA", None)
try:
    from src.core.config import Config
    from src.services import browser_captcha as bc
finally:
    if _prev_docker is None:
        os.environ.pop("DOCKER_CONTAINER", None)
    else:
        os.environ["DOCKER_CONTAINER"] = _prev_docker
    if _prev_allow is not None:
        os.environ["ALLOW_DOCKER_HEADED_CAPTCHA"] = _prev_allow


class BrowserHeadlessTests(unittest.IsolatedAsyncioTestCase):
    def test_config_browser_headless_defaults_false_and_setter_works(self):
        cfg = object.__new__(Config)
        cfg._config = {"captcha": {}}
        self.assertFalse(cfg.browser_headless)
        cfg.set_browser_headless(True)
        self.assertTrue(cfg.browser_headless)
        cfg.set_browser_headless(False)
        self.assertFalse(cfg.browser_headless)

    def test_check_available_allows_headless_under_docker_without_display(self):
        svc = object.__new__(bc.BrowserCaptchaService)
        fake_cfg = SimpleNamespace(browser_headless=True)
        with patch.object(bc, "config", fake_cfg), \
                patch.object(bc, "DOCKER_HEADED_BLOCKED", True), \
                patch.object(bc, "IS_DOCKER", True), \
                patch.object(bc, "PLAYWRIGHT_AVAILABLE", True), \
                patch.object(bc, "async_playwright", object()), \
                patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DISPLAY", None)
            svc._check_available()

    def test_check_available_blocks_headed_under_docker(self):
        svc = object.__new__(bc.BrowserCaptchaService)
        fake_cfg = SimpleNamespace(browser_headless=False)
        with patch.object(bc, "config", fake_cfg), \
                patch.object(bc, "DOCKER_HEADED_BLOCKED", True), \
                patch.object(bc, "PLAYWRIGHT_AVAILABLE", True), \
                patch.object(bc, "async_playwright", object()):
            with self.assertRaises(RuntimeError):
                svc._check_available()

    async def test_launch_uses_headless_and_chromium_channel_without_custom_executable(self):
        captured = {}

        class _FakeContext:
            async def close(self):
                pass

        class _FakeBrowser:
            async def new_context(self, **kwargs):
                return _FakeContext()

            async def close(self):
                pass

        class _FakeChromium:
            async def launch(self, **kwargs):
                captured.update(kwargs)
                return _FakeBrowser()

        class _FakePlaywright:
            chromium = _FakeChromium()

            async def stop(self):
                pass

        class _FakePlaywrightCtx:
            async def start(self):
                return _FakePlaywright()

        tb = object.__new__(bc.TokenBrowser)
        tb.token_id = 1
        tb._profile_viewport = {"width": 1280, "height": 720}
        tb._last_fingerprint = {}
        tb._resolve_proxy_runtime_config = AsyncMock(return_value=(None, None, "none"))
        tb._apply_browser_environment_patch = AsyncMock()
        tb._extract_browser_pid = lambda _b: None
        tb._write_pid_file = lambda _p: None

        fake_cfg = SimpleNamespace(
            browser_headless=True,
            browser_launch_background=True,
            browser_proxy_enabled=False,
            browser_proxy_url="",
        )
        with patch.object(bc, "config", fake_cfg), \
                patch.object(bc, "async_playwright", return_value=_FakePlaywrightCtx()), \
                patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BROWSER_EXECUTABLE_PATH", None)
            await tb._create_browser(manage_slot_pid=False)

        self.assertTrue(captured["headless"])
        self.assertEqual(captured["channel"], "chromium")
        self.assertIsNone(captured["executable_path"])
