"""Tests for /v1/models/catalog and runtime DEPRECATED_MODEL_KEY 410 circuit breaker."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import routes as api_routes
from src.core.auth import verify_api_key_flexible
from src.core.models import Token
from src.core.model_catalog import (
    build_structured_model_catalog,
    canonicalize_catalog_model_id,
    clear_runtime_deprecated_models,
    is_runtime_model_deprecated,
    mark_runtime_model_deprecated,
)
from src.services.generation_handler import GenerationHandler
from src.services.local_video_ops import _map_submission_error


class ModelCatalogAndRuntime410Tests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        clear_runtime_deprecated_models()
        self._orig_handler = api_routes.generation_handler

    def tearDown(self) -> None:
        clear_runtime_deprecated_models()
        api_routes.set_generation_handler(self._orig_handler)

    def _build_client(self, tokens=None) -> TestClient:
        app = FastAPI()
        app.include_router(api_routes.router)
        app.dependency_overrides[verify_api_key_flexible] = lambda: "test-key"
        fake_db = SimpleNamespace(get_all_tokens=AsyncMock(return_value=tokens or []))
        api_routes.set_generation_handler(SimpleNamespace(db=fake_db))
        return TestClient(app)

    def test_catalog_for_paygate_tier_two_exposes_5_image_and_2_video_models(self) -> None:
        catalog = build_structured_model_catalog(
            max_paygate_tier="PAYGATE_TIER_TWO",
            active_accounts=3,
        )
        self.assertEqual(catalog["meta"]["catalog_kind"], "upstream_live")
        self.assertEqual(catalog["meta"]["max_paygate_tier"], "PAYGATE_TIER_TWO")
        self.assertEqual(catalog["meta"]["active_accounts"], 3)

        images = {item["model"]: item for item in catalog["image"]}
        self.assertEqual(
            list(images.keys()),
            [
                "nano-banana-3",
                "nano-banana-pro",
                "nano-banana-2",
                "nano-banana-2-lite",
                "imagen-4.0-generate-preview",
            ],
        )
        for model_id in ("nano-banana-3", "nano-banana-pro", "nano-banana-2", "nano-banana-2-lite"):
            self.assertEqual(len(images[model_id]["ratios"]), 14)
            self.assertEqual(images[model_id]["resolutions"], ["1K", "2K", "4K"])
            self.assertEqual(images[model_id]["ref_limits"], {"image_to_image": {"images": 10}})
        self.assertEqual(images["nano-banana-3"]["thinking_levels"], ["low", "med", "high"])
        self.assertEqual(images["nano-banana-3"]["defaults"]["thinking_level"], "med")
        self.assertEqual(images["nano-banana-2"]["display_name"], "Nano Banana 2.1")
        self.assertIn("nano-banana-2.1", images["nano-banana-2"]["aliases"])

        imagen = images["imagen-4.0-generate-preview"]
        self.assertEqual(imagen["modes"], ["text_to_image"])
        self.assertEqual(imagen["ratios"], ["16:9", "9:16"])
        self.assertEqual(imagen["resolutions"], ["1K"])
        self.assertEqual(imagen["ref_limits"], {})

        videos = {item["model"]: item for item in catalog["video"]}
        self.assertEqual(list(videos.keys()), ["omni-1.2-flash", "veo-3.1-lite-generate-preview"])
        omni = videos["omni-1.2-flash"]
        self.assertEqual(omni["durations"], list(range(3, 16)))
        self.assertEqual(omni["resolutions"], ["720p", "360p"])
        self.assertEqual(omni["ref_limits"]["reference_image"]["images"], 10)
        veo = videos["veo-3.1-lite-generate-preview"]
        self.assertEqual(veo["durations"], [4, 6, 8])
        self.assertEqual(veo["resolutions"], ["720p"])
        self.assertEqual(veo["modes"], ["text_to_video", "first_frame", "first_last_frame"])

    def test_catalog_unlocks_8k_only_for_tier1p5(self) -> None:
        catalog = build_structured_model_catalog(
            max_paygate_tier="PAYGATE_TIER_TIER1P5",
            active_accounts=1,
        )
        images = {item["model"]: item for item in catalog["image"]}
        self.assertEqual(images["nano-banana-3"]["resolutions"], ["1K", "2K", "4K", "8K"])
        self.assertEqual(images["nano-banana-2"]["resolutions"], ["1K", "2K", "4K", "8K"])
        self.assertEqual(images["imagen-4.0-generate-preview"]["resolutions"], ["1K"])

    def test_route_catalog_reads_highest_active_token_tier_and_hides_runtime_deprecated(self) -> None:
        tokens = [
            SimpleNamespace(is_active=True, user_paygate_tier="PAYGATE_TIER_ONE"),
            SimpleNamespace(is_active=True, user_paygate_tier="PAYGATE_TIER_TWO"),
            SimpleNamespace(is_active=False, user_paygate_tier="PAYGATE_TIER_TIER1P5"),
        ]
        client = self._build_client(tokens=tokens)
        resp = client.get("/v1/models/catalog")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["meta"]["max_paygate_tier"], "PAYGATE_TIER_TWO")
        self.assertEqual(body["meta"]["active_accounts"], 2)
        self.assertEqual(len(body["image"]), 5)
        self.assertEqual(len(body["video"]), 2)

        # Trip runtime deprecation for nano-banana-pro and verify immediate removal + 410 fast-fail
        self.assertEqual(canonicalize_catalog_model_id("gemini-3.0-pro-image-landscape-2k"), "nano-banana-pro")
        mark_runtime_model_deprecated("gemini-3.0-pro-image-landscape-2k")
        self.assertTrue(is_runtime_model_deprecated("nano-banana-pro"))

        resp2 = client.get("/v1/models/catalog")
        self.assertEqual(resp2.status_code, 200)
        body2 = resp2.json()
        self.assertNotIn("nano-banana-pro", [m["model"] for m in body2["image"]])
        self.assertIn("nano-banana-pro", body2["meta"]["runtime_deprecated"])

        models_resp = client.get("/v1/models")
        self.assertEqual(models_resp.status_code, 200)
        self.assertNotIn("Nano Banana Pro", [m["id"] for m in models_resp.json()["data"]])

        gen_resp = client.post(
            "/models/nano-banana-pro:generateContent",
            json={"contents": [{"role": "user", "parts": [{"text": "hello"}]}]},
        )
        self.assertEqual(gen_resp.status_code, 410)
        self.assertEqual(gen_resp.json()["error"]["code"], 410)

    def test_local_video_ops_maps_deprecated_model_key_to_410(self) -> None:
        exc = ValueError("DEPRECATED_MODEL_KEY: veo_3_1_t2v_lite is retired")
        code, status, msg = _map_submission_error(exc)
        self.assertEqual(code, 410)
        self.assertEqual(status, "FAILED_PRECONDITION")
        self.assertIn("deprecated", msg.lower())

        exc2 = RuntimeError("upstream failed")
        setattr(exc2, "status_code", 410)
        code2, status2, _ = _map_submission_error(exc2)
        self.assertEqual(code2, 410)
        self.assertEqual(status2, "FAILED_PRECONDITION")

    async def test_handle_generation_marks_runtime_deprecated_and_returns_410(self) -> None:
        token = Token(
            id=1,
            st="st-test",
            at="at-test",
            email="u@example.com",
            is_active=True,
            image_enabled=True,
            video_enabled=True,
            current_project_id="proj-1",
            current_project_name="Proj 1",
            user_paygate_tier="PAYGATE_TIER_TWO",
        )
        db = SimpleNamespace(
            add_request_log=AsyncMock(return_value=101),
            update_request_log=AsyncMock(),
        )
        token_manager = SimpleNamespace(
            db=db,
            ensure_valid_token=AsyncMock(side_effect=lambda t: t),
            ensure_project_exists=AsyncMock(return_value="proj-1"),
            record_error=AsyncMock(),
            record_usage=AsyncMock(),
            is_at_valid=AsyncMock(return_value=True),
        )
        load_balancer = SimpleNamespace(
            select_token=AsyncMock(return_value=token),
            release_pending=AsyncMock(),
        )
        concurrency_manager = SimpleNamespace(
            acquire_image=AsyncMock(return_value=True),
            release_image=AsyncMock(),
            acquire_video=AsyncMock(return_value=True),
            release_video=AsyncMock(),
        )
        handler = GenerationHandler(
            flow_client=SimpleNamespace(prefill_remote_browser_pool=AsyncMock()),
            token_manager=token_manager,
            load_balancer=load_balancer,
            db=db,
            concurrency_manager=concurrency_manager,
            proxy_manager=SimpleNamespace(),
        )

        async def _deprecated_gen(*args, **kwargs):
            if False:
                yield ""
            raise RuntimeError("RPC failed: DEPRECATED_MODEL_KEY")

        handler._handle_image_generation = _deprecated_gen

        chunks = []
        async for chunk in handler.handle_generation(
            model="gemini-3.0-pro-image-landscape",
            prompt="a cat",
            stream=False,
        ):
            chunks.append(chunk)

        self.assertTrue(is_runtime_model_deprecated("nano-banana-pro"))
        payload = json.loads(chunks[-1])
        self.assertEqual(payload["error"]["status_code"], 410)
        self.assertEqual(payload["error"]["code"], "model_deprecated")
        token_manager.record_error.assert_not_awaited()
        self.assertEqual(load_balancer.select_token.await_count, 1)


if __name__ == "__main__":
    unittest.main()
