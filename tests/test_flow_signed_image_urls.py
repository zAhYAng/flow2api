"""Signed lh3 image links returned by the Flow frontend image RPC (ogiZ0b)."""

import base64
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.services.file_cache import FileCache
from src.services.flow_client import FlowClient


MEDIA_ID = "11111111-2222-4333-8444-555555555555"
SIGNED_URL = "https://lh3.googleusercontent.com/asb/AEOJRH-signed-example"
REDIRECT_URL = "https://lh3.google.com/rd-asb/AEOJRH-redirect-example=s512"
COOKIES = "SID=sid-value; __Secure-1PSID=psid-value"


def _signed_payload():
    # Shape observed on 2026-12-15: the media entry no longer contains "/image/" URLs.
    return [
        [
            [
                MEDIA_ID,
                None,
                "66666666-7777-4888-9999-aaaaaaaaaaaa",
                None,
                None,
                [None, None, None, None, None, SIGNED_URL],
                [
                    [
                        None,
                        1,
                        None,
                        None,
                        None,
                        None,
                        1,
                        "prompt",
                        36,
                        None,
                        None,
                        None,
                        None,
                        SIGNED_URL,
                    ]
                ],
            ]
        ]
    ]


class _Response:
    def __init__(self, status_code, content=b"", headers=None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}


class _Session:
    def __init__(self, responses):
        self.responses = responses
        self.requests = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url, headers=None, **kwargs):
        self.requests.append((url, headers or {}))
        outcome = self.responses[url]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class SignedImageUrlTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = FlowClient(None)

    def test_signed_lh3_link_is_accepted_as_image_media(self):
        result = self.client._normalize_frontend_image_generation_response(
            _signed_payload()
        )
        self.assertEqual(result["media"][0]["name"], MEDIA_ID)
        self.assertEqual(
            result["media"][0]["image"]["generatedImage"]["fifeUrl"], SIGNED_URL
        )

    def test_signed_lh3_link_is_not_treated_as_video(self):
        self.assertEqual(
            self.client._find_flow_content_url(SIGNED_URL, "video"), ""
        )

    async def test_signed_link_is_downloaded_with_session_at_full_size(self):
        preview = b"p" * 10
        original = b"o" * 100
        session = _Session(
            {
                SIGNED_URL: _Response(302, headers={"location": REDIRECT_URL}),
                REDIRECT_URL: _Response(200, preview, {"content-type": "image/png"}),
                REDIRECT_URL[: -len("=s512")] + "=s0": _Response(
                    200, original, {"content-type": "image/png"}
                ),
            }
        )
        result = self.client._normalize_frontend_image_generation_response(
            _signed_payload()
        )
        with patch("src.services.flow_frontend.AsyncSession", return_value=session):
            result = await self.client._inline_signed_frontend_images(
                result, google_cookies=COOKIES
            )

        fife_url = result["media"][0]["image"]["generatedImage"]["fifeUrl"]
        self.assertEqual(
            fife_url, "data:image/png;base64," + base64.b64encode(original).decode()
        )
        self.assertTrue(all("Cookie" in headers for _, headers in session.requests))

    async def test_transient_failure_retries_with_fresh_session_and_succeeds(self):
        original = b"recovered-2k-image" * 5
        failing_session = _Session({SIGNED_URL: RuntimeError("curl: (28) Operation timed out")})
        working_session = _Session(
            {
                SIGNED_URL: _Response(302, headers={"location": REDIRECT_URL}),
                REDIRECT_URL: _Response(200, b"preview", {"content-type": "image/jpeg"}),
                REDIRECT_URL[: -len("=s512")] + "=s0": _Response(
                    200, original, {"content-type": "image/jpeg"}
                ),
            }
        )
        result = self.client._normalize_frontend_image_generation_response(
            _signed_payload()
        )
        with (
            patch(
                "src.services.flow_frontend.AsyncSession",
                side_effect=[failing_session, working_session],
            ) as session_cls,
            patch("src.services.flow_frontend.asyncio.sleep", new=AsyncMock()),
        ):
            result = await self.client._inline_signed_frontend_images(
                result, google_cookies=COOKIES
            )

        self.assertEqual(session_cls.call_count, 2)
        fife_url = result["media"][0]["image"]["generatedImage"]["fifeUrl"]
        self.assertEqual(
            fife_url, "data:image/jpeg;base64," + base64.b64encode(original).decode()
        )

    async def test_exhausted_download_raises_instead_of_leaking_private_link(self):
        session = _Session({SIGNED_URL: _Response(403, b"denied")})
        result = self.client._normalize_frontend_image_generation_response(
            _signed_payload()
        )
        with (
            patch("src.services.flow_frontend.AsyncSession", return_value=session) as session_cls,
            patch("src.services.flow_frontend.asyncio.sleep", new=AsyncMock()),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                await self.client._inline_signed_frontend_images(
                    result, google_cookies=COOKIES
                )
        self.assertEqual(session_cls.call_count, 3)
        self.assertIn("Failed to download signed Flow image", str(ctx.exception))

    async def test_s0_error_falls_back_to_valid_preview_bytes(self):
        preview = b"\x89PNG\r\n\x1a\npreview-bytes"
        session = _Session(
            {
                SIGNED_URL: _Response(302, headers={"location": REDIRECT_URL}),
                REDIRECT_URL: _Response(200, preview, {"content-type": "image/png"}),
                REDIRECT_URL[: -len("=s512")] + "=s0": RuntimeError("reset by peer"),
            }
        )
        result = self.client._normalize_frontend_image_generation_response(
            _signed_payload()
        )
        with (
            patch("src.services.flow_frontend.AsyncSession", return_value=session),
            patch("src.services.flow_frontend.asyncio.sleep", new=AsyncMock()),
        ):
            result = await self.client._inline_signed_frontend_images(
                result, google_cookies=COOKIES
            )
        fife_url = result["media"][0]["image"]["generatedImage"]["fifeUrl"]
        self.assertEqual(
            fife_url, "data:image/png;base64," + base64.b64encode(preview).decode()
        )

    async def test_login_redirect_and_html_response_are_rejected(self):
        login_session = _Session(
            {
                SIGNED_URL: _Response(
                    302, headers={"location": "https://accounts.google.com/ServiceLogin"}
                )
            }
        )
        html_session = _Session(
            {
                SIGNED_URL: _Response(
                    200, b"<html>login</html>", {"content-type": "text/html; charset=UTF-8"}
                )
            }
        )
        for bad_session in (login_session, html_session):
            payload = self.client._normalize_frontend_image_generation_response(
                _signed_payload()
            )
            with (
                patch("src.services.flow_frontend.AsyncSession", return_value=bad_session),
                patch("src.services.flow_frontend.asyncio.sleep", new=AsyncMock()),
            ):
                with self.assertRaises(RuntimeError):
                    await self.client._inline_signed_frontend_images(
                        payload, google_cookies=COOKIES
                    )

    def test_signed_download_transport_fault_does_not_penalize_healthy_token(self):
        from src.services.generation_handler import GenerationHandler

        handler = GenerationHandler.__new__(GenerationHandler)
        self.assertFalse(
            handler._should_count_token_error(
                RuntimeError(
                    "生成失败: Failed to download signed Flow image after 3 attempts: curl: (28) Operation timed out"
                )
            )
        )
        self.assertTrue(
            handler._should_count_token_error(
                RuntimeError(
                    "生成失败: Failed to download signed Flow image after 3 attempts: Signed image link redirected to Google login"
                )
            )
        )

    async def test_legacy_image_links_are_not_refetched(self):
        legacy = {
            "media": [
                {
                    "name": MEDIA_ID,
                    "image": {
                        "generatedImage": {
                            "fifeUrl": "https://storage.googleapis.com/x/image/y.png"
                        }
                    },
                }
            ]
        }
        self.client._resolve_flow_frontend_cookie_storage = AsyncMock()
        result = await self.client._inline_signed_frontend_images(
            legacy, google_cookies=COOKIES
        )
        self.assertIs(result, legacy)
        self.client._resolve_flow_frontend_cookie_storage.assert_not_called()

    async def test_upsample_downloads_signed_lh3_link_to_base64(self):
        original = b"upscaled-4k-bytes" * 4
        session = _Session(
            {
                SIGNED_URL: _Response(302, headers={"location": REDIRECT_URL}),
                REDIRECT_URL: _Response(200, b"tiny", {"content-type": "image/jpeg"}),
                REDIRECT_URL[: -len("=s512")] + "=s0": _Response(
                    200, original, {"content-type": "image/jpeg"}
                ),
            }
        )
        self.client._get_recaptcha_token = AsyncMock(return_value=("tok-1", None))
        self.client._notify_browser_captcha_request_finished = AsyncMock()
        self.client._current_rpc = AsyncMock(return_value=[[SIGNED_URL]])
        with patch("src.services.flow_frontend.AsyncSession", return_value=session):
            encoded = await self.client.upsample_image(
                at="at-1",
                project_id="p1",
                media_id=MEDIA_ID,
                google_cookies=COOKIES,
            )
        self.assertEqual(encoded, base64.b64encode(original).decode("ascii"))

    async def test_file_cache_handles_data_uri_locally(self):
        raw = b"\x89PNG\r\n\x1a\nfake-png-body"
        data_uri = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = FileCache(cache_dir=tmpdir, default_timeout=60)
            filename = await cache.download_and_cache(data_uri, "image")
            self.assertTrue(filename.endswith(".png"))
            self.assertEqual((Path(tmpdir) / filename).read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
