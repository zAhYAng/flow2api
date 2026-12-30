"""Offline image origin routing, sAVZzc crop endpoint, and Flow tool RPC error mapping."""

import base64
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.api import flow_tools_routes, routes
from src.core.auth import verify_api_key_flexible
from src.core.database import Database
from src.core.models import Project, Token
from src.services.flow_client import FlowClient
from src.services.load_balancer import LoadBalancer
from src.services.token_manager import TokenManager


def image_url(media_id):
    return f"https://flow-content.google/image/{media_id}?size=original"


class MediaOriginsAndCropTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = str(Path(directory.name) / "flow.db")
        self.db = Database(self.path, pool_connections=True)
        self.addAsyncCleanup(self.db.close)
        await self.db.init_db()
        self.other = await self.db.add_token(
            Token(
                st="other",
                email="other@example.com",
                google_cookies="SID=other; OSID=other",
                user_paygate_tier="PAYGATE_TIER_TWO",
            )
        )
        self.owner = await self.db.add_token(
            Token(
                st="owner",
                email="owner@example.com",
                google_cookies="SID=owner; OSID=owner",
                user_paygate_tier="PAYGATE_TIER_TWO",
            )
        )
        self.project = str(uuid4())
        await self.db.add_project(
            Project(
                project_id=self.project, project_name="Campaign", token_id=self.owner
            )
        )
        self.client = self.make_client(self.db)

    def make_client(self, db):
        client = FlowClient(None, db)
        client._current_rpc = AsyncMock()
        client._frontend_cookie = AsyncMock()
        client._resolve_flow_frontend_cookie_storage = AsyncMock(return_value="offline")
        client._get_recaptcha_token = AsyncMock(return_value=("offline", None))
        client._notify_browser_captcha_request_finished = AsyncMock()
        client._get_runtime_config = lambda: SimpleNamespace(
            flow_max_retries=1, flow_image_request_timeout=90, upsample_timeout=90
        )
        return client

    def tool_handler(self, client):
        manager = TokenManager(client.db, client)
        manager.ensure_valid_token = AsyncMock(side_effect=lambda token: token)
        manager.ensure_project_exists = AsyncMock(return_value="unrelated")
        balancer = LoadBalancer(manager)
        balancer._check_extension_route = AsyncMock(return_value=(True, ""))
        return SimpleNamespace(
            flow_client=client, token_manager=manager, load_balancer=balancer
        )

    async def generate(self, ids):
        self.client._current_rpc.return_value = [[[mid, image_url(mid)] for mid in ids]]
        result, _, _ = await self.client.generate_image(
            "offline",
            self.project,
            "apple",
            "BELUGA",
            "IMAGE_ASPECT_RATIO_LANDSCAPE",
            token_id=self.owner,
        )
        self.assertEqual([item["name"] for item in result["media"]], ids)

    async def test_upload_generate_upsample_and_crop_survive_restart(self):
        uploaded, first, second, upscaled, cropped = [str(uuid4()) for _ in range(5)]
        self.client._current_rpc.return_value = [image_url(uploaded)]
        self.assertEqual(
            await self.client.upload_image(
                "offline",
                b"\x89PNG\r\n\x1a\n",
                project_id=self.project,
                token_id=self.owner,
            ),
            uploaded,
        )
        await self.generate([first, second])
        self.client._current_rpc.return_value = [[upscaled, image_url(upscaled)]]
        self.assertEqual(
            await self.client.upsample_image(
                "offline", self.project, second, token_id=self.owner
            ),
            image_url(upscaled),
        )

        await self.db.close()
        reopened = Database(self.path, pool_connections=True)
        self.addAsyncCleanup(reopened.close)
        client = self.make_client(reopened)
        handler = self.tool_handler(client)
        client._current_rpc.side_effect = [
            [[cropped]],
            [image_url(cropped), self.project],
        ]
        with patch.object(routes, "generation_handler", handler):
            result = await flow_tools_routes.flow_crop_image(
                flow_tools_routes.FlowCropRequest(
                    mediaId=upscaled, top=0.1, left=0.2, bottom=0.8, right=0.9
                )
            )
        self.assertEqual(result["mediaId"], cropped)
        self.assertEqual(result["url"], image_url(cropped))
        self.assertEqual(result["frontendRpc"], "sAVZzc+as29s")
        crop_call = client._current_rpc.await_args_list[0].kwargs
        self.assertEqual(crop_call["token_id"], self.owner)
        self.assertEqual(crop_call["project_id"], self.project)
        self.assertEqual(crop_call["argument"][3], [0.1, 0.2, 0.8, 0.9])
        handler.token_manager.ensure_project_exists.assert_not_awaited()
        for media_id, source in (
            (uploaded, "upload"),
            (first, "generate"),
            (second, "generate"),
            (upscaled, "upsample"),
            (cropped, "crop"),
        ):
            origin = await reopened.get_media_origin(media_id)
            self.assertEqual(origin["token_id"], self.owner)
            self.assertEqual(origin["project_id"], self.project)
            self.assertEqual(origin["source"], source)

    async def test_async_upsample_records_result_not_operation(self):
        source, operation, upscaled = [str(uuid4()) for _ in range(3)]
        self.client._current_rpc.side_effect = [
            [operation],
            [image_url(upscaled), self.project],
        ]
        url = await self.client.upsample_image(
            "offline",
            self.project,
            source,
            target_resolution="8K",
            token_id=self.owner,
        )
        self.assertEqual(url, image_url(upscaled))
        self.assertIsNone(await self.db.get_media_origin(operation))
        self.assertEqual((await self.db.get_media_origin(upscaled))["source"], "upsample")

    async def test_ineligible_owner_never_falls_back_to_other_account(self):
        media_id = str(uuid4())
        await self.generate([media_id])
        self.client._current_rpc.reset_mock()
        handler = self.tool_handler(self.client)
        with patch.object(routes, "generation_handler", handler):
            for fields, status in (
                ({"image_enabled": False}, 503),
                ({"is_active": False}, 409),
            ):
                await self.db.update_token(self.owner, **fields)
                with self.assertRaises(HTTPException) as error:
                    await flow_tools_routes.flow_crop_image(
                        flow_tools_routes.FlowCropRequest(mediaId=media_id)
                    )
                self.assertEqual(error.exception.status_code, status)
        self.client._current_rpc.assert_not_awaited()
        handler.token_manager.ensure_valid_token.assert_not_awaited()

    async def test_unexpected_account_selection_stops_before_dispatch(self):
        media_id = str(uuid4())
        await self.db.save_media_origin(media_id, self.owner, self.project)
        handler = self.tool_handler(self.client)
        handler.load_balancer.select_token = AsyncMock(
            return_value=await self.db.get_token(self.other)
        )
        with patch.object(routes, "generation_handler", handler):
            with self.assertRaises(HTTPException) as error:
                await flow_tools_routes.flow_crop_image(
                    flow_tools_routes.FlowCropRequest(mediaId=media_id)
                )
        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(
            handler.load_balancer.select_token.await_args.kwargs["required_token_id"],
            self.owner,
        )
        self.client._current_rpc.assert_not_awaited()

    async def test_wrong_owner_and_disabled_project_rejected(self):
        handler = self.tool_handler(self.client)
        with patch.object(routes, "generation_handler", handler):
            for active, owner in ((True, self.other), (False, self.owner)):
                project_id, media_id = str(uuid4()), str(uuid4())
                await self.db.add_project(
                    Project(
                        project_id=project_id,
                        project_name="Other",
                        token_id=owner,
                        is_active=active,
                    )
                )
                await self.db.save_media_origin(media_id, self.owner, project_id)
                with self.assertRaises(HTTPException) as error:
                    await flow_tools_routes.flow_crop_image(
                        flow_tools_routes.FlowCropRequest(mediaId=media_id)
                    )
                self.assertEqual(error.exception.status_code, 409)
        self.client._current_rpc.assert_not_awaited()
        handler.token_manager.ensure_valid_token.assert_not_awaited()

    async def test_save_failure_preserves_completed_results_and_cache(self):
        ids = [str(uuid4()), str(uuid4())]
        with patch.object(
            self.db, "save_media_origin", side_effect=OSError("disk full")
        ):
            await self.generate(ids)
        self.client._current_rpc.assert_awaited_once()
        for media_id in ids:
            self.assertEqual(
                (await self.client.lookup_media_origin(media_id))["token_id"],
                self.owner,
            )

    async def test_lookup_failure_does_not_route_to_a_random_account(self):
        handler = self.tool_handler(self.client)
        with (
            patch.object(routes, "generation_handler", handler),
            patch.object(
                self.db, "get_media_origin", side_effect=OSError("disk unavailable")
            ),
        ):
            with self.assertRaises(HTTPException) as error:
                await flow_tools_routes.flow_crop_image(
                    flow_tools_routes.FlowCropRequest(mediaId="unresolved")
                )
        self.assertEqual(error.exception.status_code, 503)
        handler.token_manager.ensure_valid_token.assert_not_awaited()

    async def test_invalid_crop_bounds_are_rejected_before_dispatch(self):
        for bad_kwargs in (
            {"top": 0.5, "bottom": 0.2},
            {"top": 0.5, "bottom": 0.5},
            {"left": 0.8, "right": 0.2},
            {"top": -0.1, "bottom": 0.5},
            {"bottom": 1.1},
            {"top": math.nan},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(HTTPException) as error:
                    await flow_tools_routes.flow_crop_image(
                        flow_tools_routes.FlowCropRequest(mediaId="image", **bad_kwargs)
                    )
                self.assertEqual(error.exception.status_code, 400)
        with self.assertRaises(ValueError):
            await self.client.crop_image("offline", self.project, "image", 0.5, 0.0, 0.2, 1.0)
        self.client._current_rpc.assert_not_awaited()

    async def test_media_origin_routing_applies_to_all_flow_editor_tools(self):
        media_id = str(uuid4())
        await self.db.save_media_origin(media_id, self.owner, self.project)
        handler = self.tool_handler(self.client)
        self.client.segment_image = AsyncMock(return_value={"segments": []})
        self.client.decompose_image_layers = AsyncMock(return_value={"layers": []})
        self.client.generate_svg_layers = AsyncMock(return_value={"svg": "<svg/>"})
        self.client.get_svg_layers = AsyncMock(return_value={"svg": "<svg/>"})
        self.client.upsample_image = AsyncMock(return_value=image_url(media_id))

        with patch.object(routes, "generation_handler", handler):
            await flow_tools_routes.flow_segment_image(
                flow_tools_routes.FlowMediaToolRequest(mediaId=media_id)
            )
            await flow_tools_routes.flow_decompose_image_layers(
                flow_tools_routes.FlowMediaToolRequest(mediaId=media_id)
            )
            await flow_tools_routes.flow_generate_svg(
                flow_tools_routes.FlowSvgGenerateRequest(prompt="logo", mediaId=media_id)
            )
            await flow_tools_routes.flow_get_svg(media_id)
            await flow_tools_routes.flow_upsample_image(
                flow_tools_routes.FlowUpsampleRequest(mediaId=media_id, resolution="2K")
            )

        for mock_fn in (
            self.client.segment_image,
            self.client.decompose_image_layers,
            self.client.generate_svg_layers,
            self.client.get_svg_layers,
            self.client.upsample_image,
        ):
            self.assertEqual(mock_fn.await_args.kwargs["token_id"], self.owner)
            self.assertEqual(mock_fn.await_args.args[1], self.project)
        handler.token_manager.ensure_project_exists.assert_not_awaited()


class FlowImageToolErrorTranslationTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(routes.router)
        self.app.include_router(flow_tools_routes.router)
        self.app.dependency_overrides[verify_api_key_flexible] = lambda: "test-key"
        self.client = TestClient(self.app)

    def _make_stub_handler(self):
        token = SimpleNamespace(
            id=1,
            at="at-1",
            google_cookies="SID=1",
            user_paygate_tier="PAYGATE_TIER_TWO",
        )
        flow_client = SimpleNamespace(
            lookup_media_origin=AsyncMock(return_value=None),
            upload_image=AsyncMock(return_value="uploaded-1"),
            segment_image=AsyncMock(return_value={"segments": []}),
            decompose_image_layers=AsyncMock(return_value={"layers": []}),
            generate_svg_layers=AsyncMock(return_value={"svg": "<svg/>"}),
            get_svg_layers=AsyncMock(return_value={"svg": "<svg/>"}),
            upsample_image=AsyncMock(return_value="https://flow-content.google/image/up.png"),
            crop_image=AsyncMock(
                return_value={
                    "mediaId": "cropped-1",
                    "sourceMediaId": "m-1",
                    "url": "https://flow-content.google/image/cropped-1.png",
                    "bounds": {"top": 0.0, "left": 0.0, "bottom": 1.0, "right": 1.0},
                    "frontendRpc": "sAVZzc+as29s",
                }
            ),
        )
        token_manager = SimpleNamespace(
            ensure_valid_token=AsyncMock(return_value=token),
            ensure_project_exists=AsyncMock(return_value="proj-1"),
        )
        load_balancer = SimpleNamespace(
            select_token=AsyncMock(return_value=token),
        )
        return (
            SimpleNamespace(
                flow_client=flow_client,
                token_manager=token_manager,
                load_balancer=load_balancer,
            ),
            flow_client,
        )

    def test_flow_image_tool_routes_translate_rpc_errors_cleanly(self):
        handler, flow_client = self._make_stub_handler()
        with patch.object(routes, "generation_handler", handler):
            # FLOW_SDK_REQUIRED -> 422 on SVG endpoints
            flow_client.generate_svg_layers.side_effect = RuntimeError(
                "Flow frontend RPC rejected: rpc=NY6MHc, error=FLOW_SDK_REQUIRED"
            )
            r_svg_gen = self.client.post("/v1/flow/images/svg", json={"prompt": "cat"})
            self.assertEqual(r_svg_gen.status_code, 422)
            self.assertIn("FLOW_SDK_REQUIRED", r_svg_gen.json()["detail"])

            flow_client.get_svg_layers.side_effect = RuntimeError(
                "Flow frontend RPC rejected: rpc=IeYTke, error=FLOW_SDK_REQUIRED"
            )
            r_svg_get = self.client.get("/v1/flow/images/svg/svg-1")
            self.assertEqual(r_svg_get.status_code, 422)
            self.assertIn("FLOW_SDK_REQUIRED", r_svg_get.json()["detail"])

            # MODEL_REQUIREMENT_MISMATCH -> 422 on upsample
            flow_client.upsample_image.side_effect = RuntimeError(
                "Flow frontend RPC rejected: rpc=SPrCad, error=MODEL_REQUIREMENT_MISMATCH"
            )
            r_up = self.client.post(
                "/v1/flow/images/upsample", json={"mediaId": "m-1", "resolution": "2K"}
            )
            self.assertEqual(r_up.status_code, 422)
            self.assertIn("MODEL_REQUIREMENT_MISMATCH", r_up.json()["detail"])

            # INVALID_ARGUMENT / code=[3, ...] / code=[3] / scalar code=3 -> 400
            for err_msg in (
                "Flow frontend RPC rejected: rpc=CsdYNb, error=INVALID_ARGUMENT",
                "Flow frontend RPC rejected: rpc=CsdYNb, code=[3, 'bad media']",
                "Flow frontend RPC rejected: rpc=CsdYNb, code=[3]",
                "Flow frontend RPC rejected: rpc=CsdYNb, code=3",
                "Flow frontend RPC rejected: rpc=CsdYNb, code=3, extra",
            ):
                flow_client.segment_image.side_effect = RuntimeError(err_msg)
                resp = self.client.post("/v1/flow/images/segments", json={"mediaId": "m-1"})
                self.assertEqual(resp.status_code, 400, msg=err_msg)
                self.assertEqual(resp.json()["detail"], err_msg)

            # PERMISSION_DENIED / code=[7, ...] / code=[7] / scalar code=7 -> 403
            for err_msg in (
                "Flow frontend RPC rejected: rpc=b7qELb, error=PERMISSION_DENIED",
                "Flow frontend RPC rejected: rpc=b7qELb, code=[7, 'forbidden']",
                "Flow frontend RPC rejected: rpc=b7qELb, code=[7]",
                "Flow frontend RPC rejected: rpc=b7qELb, code=7",
                "Flow frontend RPC rejected: rpc=b7qELb, code=7, extra",
            ):
                flow_client.decompose_image_layers.side_effect = RuntimeError(err_msg)
                resp = self.client.post(
                    "/v1/flow/images/decompose-layers", json={"mediaId": "m-1"}
                )
                self.assertEqual(resp.status_code, 403, msg=err_msg)
                self.assertEqual(resp.json()["detail"], err_msg)

            # Non-matching multi-digit codes (code=30/70, code=[30]/[70]) and generic code=[13] -> 502
            for err_msg in (
                "Flow frontend RPC rejected: rpc=CsdYNb, code=[13]",
                "Flow frontend RPC rejected: rpc=CsdYNb, code=30",
                "Flow frontend RPC rejected: rpc=CsdYNb, code=[30]",
                "Flow frontend RPC rejected: rpc=CsdYNb, code=[30, 'other']",
                "Flow frontend RPC rejected: rpc=b7qELb, code=70",
                "Flow frontend RPC rejected: rpc=b7qELb, code=[70]",
                "Flow frontend RPC rejected: rpc=b7qELb, code=[70, 'other']",
            ):
                flow_client.segment_image.side_effect = RuntimeError(err_msg)
                r_502 = self.client.post("/v1/flow/images/segments", json={"mediaId": "m-1"})
                self.assertEqual(r_502.status_code, 502, msg=err_msg)
                self.assertEqual(r_502.json()["detail"], err_msg)

            # Existing HTTPException passes through unchanged
            flow_client.segment_image.side_effect = HTTPException(
                status_code=429, detail="rate limited"
            )
            r_429 = self.client.post("/v1/flow/images/segments", json={"mediaId": "m-1"})
            self.assertEqual(r_429.status_code, 429)
            self.assertEqual(r_429.json()["detail"], "rate limited")

            # Crop endpoint: success, ValueError -> 400, RPC error -> translated status
            r_crop_ok = self.client.post(
                "/v1/flow/images/crop",
                json={"mediaId": "m-1", "top": 0.1, "left": 0.1, "bottom": 0.9, "right": 0.9},
            )
            self.assertEqual(r_crop_ok.status_code, 200)
            self.assertEqual(r_crop_ok.json()["mediaId"], "cropped-1")

            flow_client.crop_image.side_effect = ValueError("bad bounds")
            r_crop_val = self.client.post("/v1/flow/images/crop", json={"mediaId": "m-1"})
            self.assertEqual(r_crop_val.status_code, 400)
            self.assertEqual(r_crop_val.json()["detail"], "bad bounds")

            flow_client.crop_image.side_effect = RuntimeError(
                "Flow frontend RPC rejected: rpc=sAVZzc, code=[7]"
            )
            r_crop_perm = self.client.post("/v1/flow/images/crop", json={"mediaId": "m-1"})
            self.assertEqual(r_crop_perm.status_code, 403)

            # Upload RPC failure in _prepare_flow_image_tool_context is also mapped cleanly
            flow_client.upload_image.side_effect = RuntimeError(
                "Flow frontend RPC rejected: rpc=upload, error=INVALID_ARGUMENT"
            )
            data_url = "data:image/png;base64," + base64.b64encode(
                b"\x89PNG\r\n\x1a\n"
            ).decode("ascii")
            r_upload = self.client.post(
                "/v1/flow/images/segments", json={"image": data_url}
            )
            self.assertEqual(r_upload.status_code, 400)
            self.assertIn("INVALID_ARGUMENT", r_upload.json()["detail"])

    def test_crop_route_mounted_on_app_with_zero_duplicate_routes(self):
        from src.main import app

        seen = set()
        duplicates = []
        for route in app.routes:
            path = getattr(route, "path", None)
            methods = getattr(route, "methods", None)
            if not path or not methods:
                continue
            for method in methods:
                key = (method, path)
                if key in seen:
                    duplicates.append(key)
                seen.add(key)

        self.assertEqual(duplicates, [], msg=f"Duplicate routes found: {duplicates}")
        for method, expected_path in (
            ("POST", "/v1/flow/images/segments"),
            ("POST", "/v1/flow/images/decompose-layers"),
            ("POST", "/v1/flow/images/svg"),
            ("GET", "/v1/flow/images/svg/{media_id}"),
            ("POST", "/v1/flow/images/crop"),
            ("POST", "/v1/flow/images/upsample"),
        ):
            self.assertIn((method, expected_path), seen)


if __name__ == "__main__":
    unittest.main()
