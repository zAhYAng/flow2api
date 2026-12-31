"""Phase 2 PR #231 Flow client/RPC tests: sAVZzc crop, media origin metadata, and lh3/as29s hardening."""

import base64
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.services.flow_client import FlowClient


def _image_url(media_id: str) -> str:
    return f"https://flow-content.google/image/{media_id}?size=original"


class _FakeOriginDB:
    """In-memory stand-in for Database.save_media_origin / get_media_origin (Wave 1 isolation)."""

    def __init__(self):
        self.rows = {}
        self.save_error = None
        self.get_error = None

    async def save_media_origin(
        self,
        media_id: str,
        token_id: int,
        project_id=None,
        source: str = "unknown",
        max_rows: int = 20000,
    ) -> None:
        if self.save_error is not None:
            raise self.save_error
        self.rows[media_id] = {
            "media_id": media_id,
            "token_id": int(token_id),
            "project_id": project_id,
            "source": source,
            "created_at": 1700000000,
        }

    async def get_media_origin(self, media_id: str):
        if self.get_error is not None:
            raise self.get_error
        row = self.rows.get(media_id)
        return dict(row) if row else None


class _Response:
    def __init__(self, status_code, content=b"", headers=None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}


class _Session:
    def __init__(self, responses):
        self.responses = responses

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url, headers=None, **kwargs):
        outcome = self.responses[url]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _make_client(db=None) -> FlowClient:
    client = FlowClient(None, db)
    client._current_rpc = AsyncMock()
    client._frontend_cookie = AsyncMock(return_value="SID=test-cookie")
    client._resolve_flow_frontend_cookie_storage = AsyncMock(
        return_value="SID=test-cookie"
    )
    client._get_recaptcha_token = AsyncMock(return_value=("rc-token", None))
    client._notify_browser_captcha_request_finished = AsyncMock()
    client._get_runtime_config = lambda: types.SimpleNamespace(
        flow_max_retries=1,
        flow_image_request_timeout=90,
        upsample_timeout=90,
        captcha_method="personal",
        video_captcha_method="personal",
    )
    return client


class FlowMediaOriginAndCropPhase2Tests(unittest.IsolatedAsyncioTestCase):
    async def test_upload_generate_upsample_and_crop_record_media_origins(self):
        db = _FakeOriginDB()
        client = _make_client(db)
        project_id = str(uuid4())
        token_id = 17
        uploaded, gen1, gen2, upscaled, cropped = [str(uuid4()) for _ in range(5)]

        # 1. upload_image -> source="upload"
        client._current_rpc.return_value = [_image_url(uploaded)]
        returned_upload = await client.upload_image(
            "at-1",
            b"\x89PNG\r\n\x1a\n",
            project_id=project_id,
            token_id=token_id,
            google_cookies="SID=test-cookie",
        )
        self.assertEqual(returned_upload, uploaded)

        # 2. generate_image (multi-image) -> source="generate"
        client._current_rpc.return_value = [
            [[gen1, _image_url(gen1)], [gen2, _image_url(gen2)]]
        ]
        gen_result, _, _ = await client.generate_image(
            "at-1",
            project_id,
            "red apple",
            "BELUGA",
            "IMAGE_ASPECT_RATIO_LANDSCAPE",
            token_id=token_id,
            google_cookies="SID=test-cookie",
        )
        self.assertEqual([m["name"] for m in gen_result["media"]], [gen1, gen2])

        # 3. upsample_image (4K SPrCad) -> source="upsample"
        client._current_rpc.return_value = [[upscaled, _image_url(upscaled)]]
        up_result = await client.upsample_image(
            "at-1",
            project_id,
            gen2,
            target_resolution="UPSAMPLE_IMAGE_RESOLUTION_4K",
            token_id=token_id,
            google_cookies="SID=test-cookie",
        )
        self.assertEqual(up_result, _image_url(upscaled))

        # 4. crop_image (sAVZzc + as29s) -> source="crop"
        client._current_rpc.side_effect = [
            [[cropped]],
            [_image_url(cropped), project_id],
        ]
        crop_result = await client.crop_image(
            "at-1",
            project_id,
            upscaled,
            0.1,
            0.2,
            0.8,
            0.9,
            token_id=token_id,
            google_cookies="SID=test-cookie",
        )
        self.assertEqual(crop_result["mediaId"], cropped)
        self.assertEqual(crop_result["sourceMediaId"], upscaled)
        self.assertEqual(crop_result["url"], _image_url(cropped))
        self.assertEqual(
            crop_result["bounds"], {"top": 0.1, "left": 0.2, "bottom": 0.8, "right": 0.9}
        )
        self.assertEqual(crop_result["frontendRpc"], "sAVZzc+as29s")

        crop_rpc_kwargs = client._current_rpc.await_args_list[-2].kwargs
        self.assertEqual(crop_rpc_kwargs["rpc_id"], "sAVZzc")
        self.assertEqual(crop_rpc_kwargs["argument"][0], 1)
        self.assertEqual(crop_rpc_kwargs["argument"][1], upscaled)
        self.assertEqual(crop_rpc_kwargs["argument"][3], [0.1, 0.2, 0.8, 0.9])

        # Verify all 5 media origins persisted to DB and retrievable by a fresh client
        fresh_client = _make_client(db)
        for media_id, expected_source in (
            (uploaded, "upload"),
            (gen1, "generate"),
            (gen2, "generate"),
            (upscaled, "upsample"),
            (cropped, "crop"),
        ):
            origin = await fresh_client.lookup_media_origin(media_id)
            self.assertIsNotNone(origin, msg=f"missing origin for {expected_source}")
            self.assertEqual(origin["token_id"], token_id)
            self.assertEqual(origin["project_id"], project_id)
            self.assertEqual(origin["source"], expected_source)

    async def test_async_8k_upsample_records_result_id_not_operation_uuid(self):
        db = _FakeOriginDB()
        client = _make_client(db)
        project_id, source, operation, upscaled = [str(uuid4()) for _ in range(4)]
        client._current_rpc.side_effect = [
            [operation],
            [_image_url(upscaled), project_id],
        ]

        url = await client.upsample_image(
            "at-1",
            project_id,
            source,
            target_resolution="8K",
            token_id=23,
            google_cookies="SID=test-cookie",
        )
        self.assertEqual(url, _image_url(upscaled))
        self.assertIsNone(await client.lookup_media_origin(operation))
        origin = await client.lookup_media_origin(upscaled)
        self.assertIsNotNone(origin)
        self.assertEqual(origin["token_id"], 23)
        self.assertEqual(origin["project_id"], project_id)
        self.assertEqual(origin["source"], "upsample")

    async def test_crop_image_validates_bounds_before_dispatch(self):
        client = _make_client()
        project_id = str(uuid4())
        bad_bounds = (
            (0.5, 0.0, 0.2, 1.0),
            (0.5, 0.0, 0.5, 1.0),
            (0.0, 0.8, 1.0, 0.2),
            (0.0, 0.5, 1.0, 0.5),
            (-0.1, 0.0, 0.5, 1.0),
            (0.0, 0.0, 1.1, 1.0),
            (math.nan, 0.0, 1.0, 1.0),
        )
        for top, left, bottom, right in bad_bounds:
            with self.subTest(bounds=(top, left, bottom, right)):
                with self.assertRaises(ValueError):
                    await client.crop_image(
                        "at-1", project_id, str(uuid4()), top, left, bottom, right
                    )
        client._current_rpc.assert_not_awaited()

    async def test_crop_image_handles_as29s_failure_without_failing_crop(self):
        db = _FakeOriginDB()
        client = _make_client(db)
        project_id, source, cropped = [str(uuid4()) for _ in range(3)]
        client._current_rpc.side_effect = [
            [[cropped]],
            RuntimeError("Flow frontend RPC rejected: rpc=as29s, code=[5]"),
        ]

        result = await client.crop_image(
            "at-1",
            project_id,
            source,
            0.0,
            0.0,
            0.5,
            0.5,
            token_id=9,
            google_cookies="SID=test-cookie",
        )
        self.assertEqual(result["mediaId"], cropped)
        self.assertIsNone(result["url"])
        self.assertEqual(result["frontendRpc"], "sAVZzc")
        origin = await client.lookup_media_origin(cropped)
        self.assertEqual(origin["source"], "crop")

    async def test_crop_image_inlines_signed_lh3_and_never_leaks_raw_lh3(self):
        signed_url = "https://lh3.googleusercontent.com/asb/AEOJRH-crop-signed"
        redirect_url = "https://lh3.google.com/rd-asb/AEOJRH-crop-redir=s512"
        original_bytes = b"full-res-cropped-image-bytes"

        # Case 1: as29s returns signed lh3 -> downloaded at =s0 and returned as data: URI
        client = _make_client()
        project_id, source, cropped = [str(uuid4()) for _ in range(3)]
        client._current_rpc.side_effect = [
            [[cropped]],
            [signed_url, project_id],
        ]
        session = _Session(
            {
                signed_url: _Response(302, headers={"location": redirect_url}),
                redirect_url: _Response(200, b"small", {"content-type": "image/png"}),
                redirect_url[: -len("=s512")] + "=s0": _Response(
                    200, original_bytes, {"content-type": "image/png"}
                ),
            }
        )
        with patch("src.services.flow_frontend.AsyncSession", return_value=session):
            result = await client.crop_image(
                "at-1",
                project_id,
                source,
                0.1,
                0.1,
                0.9,
                0.9,
                token_id=5,
                google_cookies="SID=test-cookie",
            )
        self.assertEqual(
            result["url"],
            "data:image/png;base64," + base64.b64encode(original_bytes).decode("ascii"),
        )
        self.assertEqual(result["frontendRpc"], "sAVZzc+as29s")

        # Case 2: signed lh3 download fails -> NEVER leak raw lh3 URL; degrade cleanly to None
        client2 = _make_client()
        client2._current_rpc.side_effect = [
            [[cropped]],
            [signed_url, project_id],
        ]
        failing_session = _Session({signed_url: _Response(403, b"forbidden")})
        with (
            patch(
                "src.services.flow_frontend.AsyncSession", return_value=failing_session
            ),
            patch("src.services.flow_frontend.asyncio.sleep", new=AsyncMock()),
        ):
            result2 = await client2.crop_image(
                "at-1",
                project_id,
                source,
                0.1,
                0.1,
                0.9,
                0.9,
                token_id=5,
                google_cookies="SID=test-cookie",
            )
        self.assertIsNone(result2["url"])
        self.assertEqual(result2["frontendRpc"], "sAVZzc")

    async def test_crop_image_raises_when_response_missing_new_media_id(self):
        client = _make_client()
        project_id = str(uuid4())
        source = str(uuid4())
        for bad_payload in ([source, project_id], [[]], []):
            with self.subTest(payload=bad_payload):
                client._current_rpc.return_value = bad_payload
                with self.assertRaisesRegex(RuntimeError, "missing new mediaId"):
                    await client.crop_image("at-1", project_id, source, 0.0, 0.0, 1.0, 1.0)

    async def test_record_media_origin_swallows_db_error_and_lookup_propagates_db_error(
        self,
    ):
        db = _FakeOriginDB()
        db.save_error = OSError("disk full")
        client = _make_client(db)
        mid = str(uuid4())
        project_id = str(uuid4())

        # Save error must not raise and must still populate LRU
        await client.record_media_origin(
            f"projects/{project_id}/media/{mid}/", 12, project_id, source="generate"
        )
        cached = await client.lookup_media_origin(mid)
        self.assertEqual(cached["media_id"], mid)
        self.assertEqual(cached["token_id"], 12)

        # Lookup error on a DB miss must propagate so callers do not route to a random account
        db.get_error = OSError("disk unavailable")
        with self.assertRaises(OSError):
            await client.lookup_media_origin(str(uuid4()))

    def test_find_media_url_prefers_direct_image_url_over_signed_lh3(self):
        lh3 = "https://lh3.googleusercontent.com/asb/preview-link"
        direct = _image_url(str(uuid4()))
        self.assertEqual(FlowClient._find_media_url([lh3, [direct]]), direct)
        self.assertEqual(FlowClient._find_media_url([lh3]), lh3)


if __name__ == "__main__":
    unittest.main()
