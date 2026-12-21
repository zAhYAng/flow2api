"""Offline unit tests for RotateCookies refresh in ProtocolLogin."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from curl_cffi import CurlInfo

from src.services.protocol_login import (
    FLOW_BASE,
    ROTATE_COOKIES_BODY,
    ROTATE_COOKIES_URL,
    ProtocolLogin,
)


def _curl_cookie_line(domain: str, include_subdomains: str, path: str, secure: str, expiry: int, name: str, value: str) -> bytes:
    return "\t".join([domain, include_subdomains, path, secure, str(expiry), name, value]).encode("utf-8")


class _FakeSession:
    def __init__(self, post_handler=None, get_handler=None, **kwargs):
        self.init_kwargs = kwargs
        self.curl_options = {}
        self.post_calls = []
        self.get_calls = []
        self._post_handler = post_handler
        self._get_handler = get_handler

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url, **kwargs):
        self.post_calls.append((url, kwargs))
        if self._post_handler:
            return await self._post_handler(url, **kwargs)
        return SimpleNamespace(status_code=200, headers={})

    async def get(self, url, **kwargs):
        self.get_calls.append((url, kwargs))
        if self._get_handler:
            return await self._get_handler(url, **kwargs)
        return SimpleNamespace(
            status_code=200,
            url=f"{FLOW_BASE}/projects",
            headers={},
            text='boq_labs-ai-sandbox-frontend_123 "oPEP7c":"tester@example.com"',
            infos={
                CurlInfo.COOKIELIST: [
                    _curl_cookie_line(".google.com", "TRUE", "/", "TRUE", 4102444800, "SID", "sid-new"),
                    _curl_cookie_line(".google.com", "TRUE", "/", "TRUE", 4102444800, "__Secure-1PSID", "psid-new"),
                    _curl_cookie_line(".google.com", "TRUE", "/", "TRUE", 4102444800, "__Secure-1PSIDTS", "ts-new"),
                    _curl_cookie_line("flow.google.com", "FALSE", "/", "TRUE", 4102444800, "OSID", "osid-new"),
                ]
            },
        )


def _cookie_storage(include_google_account: bool = True) -> str:
    items = [
        {
            "name": "OSID",
            "value": "osid-old",
            "domain": "flow.google.com",
            "path": "/",
            "secure": True,
            "httpOnly": True,
            "hostOnly": True,
        }
    ]
    if include_google_account:
        items.extend(
            [
                {
                    "name": "SID",
                    "value": "sid-old",
                    "domain": ".google.com",
                    "path": "/",
                    "secure": False,
                    "httpOnly": False,
                    "hostOnly": False,
                },
                {
                    "name": "__Secure-1PSID",
                    "value": "psid-old",
                    "domain": ".google.com",
                    "path": "/",
                    "secure": True,
                    "httpOnly": True,
                    "hostOnly": False,
                },
            ]
        )
    return json.dumps(items)


class ProtocolLoginRotateCookiesTests(unittest.IsolatedAsyncioTestCase):
    async def test_calls_rotate_cookies_before_flow_get_and_exports_refreshed_jar(self):
        created = []

        def fake_session(**kwargs):
            sess = _FakeSession(**kwargs)
            created.append(sess)
            return sess

        with patch("src.services.protocol_login.AsyncSession", side_effect=fake_session):
            res = await ProtocolLogin().login(_cookie_storage(include_google_account=True))

        self.assertTrue(res["success"])
        self.assertEqual(res["email"], "tester@example.com")
        sess = created[0]
        self.assertEqual(len(sess.post_calls), 1)
        url, kwargs = sess.post_calls[0]
        self.assertEqual(url, ROTATE_COOKIES_URL)
        self.assertEqual(kwargs["data"], ROTATE_COOKIES_BODY)
        self.assertEqual(kwargs["headers"]["Content-Type"], "application/json")
        self.assertEqual(kwargs["headers"]["Origin"], "https://accounts.google.com")
        self.assertEqual(kwargs["headers"]["Referer"], "https://accounts.google.com/")
        self.assertEqual(len(sess.get_calls), 1)
        self.assertEqual(sess.get_calls[0][0], f"{FLOW_BASE}/projects")

        exported = json.loads(res["google_cookies"])
        by_name = {c["name"]: c["value"] for c in exported}
        self.assertEqual(by_name["__Secure-1PSIDTS"], "ts-new")
        self.assertEqual(by_name["OSID"], "osid-new")
        self.assertEqual(by_name["SID"], "sid-new")

    async def test_skips_rotate_cookies_without_trigger_cookies(self):
        # Include HSID to satisfy cookie-scope validation, while omitting
        # SID / __Secure-1PSID / __Secure-3PSID which trigger RotateCookies.
        storage = json.dumps(
            [
                {
                    "name": "OSID",
                    "value": "osid-old",
                    "domain": "flow.google.com",
                    "path": "/",
                    "secure": True,
                    "httpOnly": True,
                    "hostOnly": True,
                },
                {
                    "name": "HSID",
                    "value": "hsid-old",
                    "domain": ".google.com",
                    "path": "/",
                    "secure": False,
                    "httpOnly": True,
                    "hostOnly": False,
                },
            ]
        )
        created = []

        def fake_session(**kwargs):
            sess = _FakeSession(**kwargs)
            created.append(sess)
            return sess

        with patch("src.services.protocol_login.AsyncSession", side_effect=fake_session):
            res = await ProtocolLogin().login(storage)

        self.assertTrue(res["success"])
        self.assertEqual(len(created[0].post_calls), 0)
        self.assertEqual(len(created[0].get_calls), 1)

    async def test_rotate_cookies_http_error_falls_back_to_flow_check(self):
        async def fail_post(url, **kwargs):
            return SimpleNamespace(status_code=400, headers={})

        created = []

        def fake_session(**kwargs):
            sess = _FakeSession(post_handler=fail_post, **kwargs)
            created.append(sess)
            return sess

        with patch("src.services.protocol_login.AsyncSession", side_effect=fake_session):
            res = await ProtocolLogin().login(_cookie_storage(include_google_account=True))

        self.assertTrue(res["success"])
        self.assertEqual(len(created[0].post_calls), 1)
        self.assertEqual(len(created[0].get_calls), 1)

    async def test_rotate_cookies_exception_falls_back_to_flow_check(self):
        async def boom_post(url, **kwargs):
            raise RuntimeError("network down")

        created = []

        def fake_session(**kwargs):
            sess = _FakeSession(post_handler=boom_post, **kwargs)
            created.append(sess)
            return sess

        with patch("src.services.protocol_login.AsyncSession", side_effect=fake_session):
            res = await ProtocolLogin().login(_cookie_storage(include_google_account=True))

        self.assertTrue(res["success"])
        self.assertEqual(len(created[0].post_calls), 1)
        self.assertEqual(len(created[0].get_calls), 1)

    async def test_follows_same_origin_redirect_with_extra_cookie_header(self):
        calls = {"n": 0}

        async def redirect_then_ok(url, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return SimpleNamespace(
                    status_code=302,
                    url=f"{FLOW_BASE}/projects",
                    headers={"location": "/studio"},
                    text="",
                    infos={
                        CurlInfo.COOKIELIST: [
                            _curl_cookie_line(".google.com", "TRUE", "/", "TRUE", 4102444800, "SID", "sid-v1"),
                            _curl_cookie_line("flow.google.com", "FALSE", "/", "TRUE", 4102444800, "OSID", "osid-v1"),
                        ]
                    },
                )
            return SimpleNamespace(
                status_code=200,
                url=f"{FLOW_BASE}/studio",
                headers={},
                text='boq_labs-ai-sandbox-frontend_123 "oPEP7c":"tester@example.com"',
                infos={
                    CurlInfo.COOKIELIST: [
                        _curl_cookie_line(".google.com", "TRUE", "/", "TRUE", 4102444800, "SID", "sid-v2"),
                        _curl_cookie_line("flow.google.com", "FALSE", "/", "TRUE", 4102444800, "OSID", "osid-v2"),
                    ]
                },
            )

        # Duplicate OSID triggers FlowCookieJar.extra_cookie_header -> manual redirect loop
        dup_storage = json.dumps(
            [
                {"name": "OSID", "value": "osid-a", "domain": "flow.google.com", "path": "/", "secure": True, "httpOnly": True, "hostOnly": True},
                {"name": "OSID", "value": "osid-b", "domain": "flow.google.com", "path": "/", "secure": True, "httpOnly": True, "hostOnly": True},
                {"name": "SID", "value": "sid-0", "domain": ".google.com", "path": "/", "secure": False, "httpOnly": False, "hostOnly": False},
            ]
        )

        created = []

        def fake_session(**kwargs):
            sess = _FakeSession(get_handler=redirect_then_ok, **kwargs)
            created.append(sess)
            return sess

        with patch("src.services.protocol_login.AsyncSession", side_effect=fake_session):
            res = await ProtocolLogin().login(dup_storage)

        self.assertTrue(res["success"])
        self.assertEqual([u for u, _ in created[0].get_calls], [f"{FLOW_BASE}/projects", f"{FLOW_BASE}/studio"])
        self.assertFalse(created[0].get_calls[0][1]["allow_redirects"])
