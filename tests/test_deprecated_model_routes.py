"""Route-level tests for retired Flow video model filtering and HTTP 410 fast-fail."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import routes as api_routes
from src.core.auth import verify_api_key_flexible
from src.services.generation_handler import MODEL_CONFIG


def _make_stub_handler():
    async def _empty_stream(*args, **kwargs):
        if False:
            yield ""  # pragma: no cover

    handler = SimpleNamespace(
        handle_generation=MagicMock(side_effect=_empty_stream),
        submit_gemini_video=AsyncMock(return_value="operations/op-active"),
        get_gemini_video_operation=AsyncMock(return_value=None),
    )
    return handler


class DeprecatedModelRoutesTests(unittest.IsolatedAsyncioTestCase):
    def _build_test_client(self, handler=None) -> TestClient:
        prev_handler = api_routes.generation_handler
        api_routes.set_generation_handler(handler or _make_stub_handler())
        self.addCleanup(api_routes.set_generation_handler, prev_handler)

        app = FastAPI()
        app.include_router(api_routes.router)
        app.dependency_overrides[verify_api_key_flexible] = lambda: "test-key"
        return TestClient(app)

    def test_public_model_catalogs_preserve_friendly_names_and_hide_retired_videos(self):
        client = self._build_test_client()

        openai_resp = client.get("/v1/models")
        self.assertEqual(openai_resp.status_code, 200)
        openai_ids = {item["id"] for item in openai_resp.json()["data"]}
        for active_display in (
            "Nano Banana 3",
            "Nano Banana Pro",
            "Nano Banana 2.1",
            "Nano Banana 2 Lite",
            "Omni 1.2 Flash",
            "Omni 1.2 Flash Extend",
            "Veo 3.1 - Lite",
        ):
            self.assertIn(active_display, openai_ids)
        for retired_display in (
            "Omni 1.1 Flash",
            "Veo 3.1 - Fast",
            "Veo 3.1 - Quality",
        ):
            self.assertNotIn(retired_display, openai_ids)

        gemini_resp = client.get("/v1beta/models")
        self.assertEqual(gemini_resp.status_code, 200)
        gemini_names = {item["displayName"] for item in gemini_resp.json()["models"]}
        self.assertIn("Omni 1.2 Flash", gemini_names)
        self.assertIn("Omni 1.2 Flash Extend", gemini_names)
        self.assertIn("Veo 3.1 - Lite", gemini_names)
        self.assertNotIn("Omni 1.1 Flash", gemini_names)
        self.assertNotIn("Veo 3.1 - Fast", gemini_names)
        self.assertNotIn("Veo 3.1 - Quality", gemini_names)

    def test_internal_model_catalogs_exclude_retired_videos(self):
        internal_openai_ids = {
            item["id"] for item in api_routes._get_internal_openai_model_catalog()
        }
        internal_gemini = api_routes._get_internal_gemini_model_catalog()

        for active in ("omni_1_2_8s", "omni_1_2_extend_8s", "veo_3_1_t2v_lite_landscape"):
            self.assertIn(active, internal_openai_ids)
            self.assertIn(active, internal_gemini)

        for retired in (
            "veo_3_1_t2v_fast_landscape",
            "veo_3_1_t2v_landscape",
            "veo-3.1-fast-extend",
            "veo-3.1-quality-extend",
            "veo-3.1-lite-extend",
            "omni_8s",
        ):
            self.assertNotIn(retired, internal_openai_ids)
            self.assertNotIn(retired, internal_gemini)

    def test_retired_models_reject_before_loading_reference_images(self):
        handler = _make_stub_handler()
        client = self._build_test_client(handler)
        image = "https://example.invalid/reference.png"
        gemini = {
            "contents": [
                {
                    "parts": [
                        {
                            "fileData": {
                                "mimeType": "image/png",
                                "fileUri": image,
                            }
                        }
                    ]
                }
            ]
        }
        with patch.object(
            api_routes, "retrieve_image_data", AsyncMock(return_value=None)
        ) as load:
            for path, payload in (
                (
                    "/v1/chat/completions",
                    {
                        "model": "veo-3.1-fast",
                        "messages": [{"role": "user", "content": "ocean"}],
                        "image": image,
                    },
                ),
                (
                    "/v1/chat/completions",
                    {
                        "model": "Veo 3.1 - Fast",
                        "messages": [{"role": "user", "content": "ocean"}],
                        "image": image,
                    },
                ),
                ("/v1beta/models/veo-3.1-fast:generateContent", gemini),
                ("/v1beta/models/veo-3.1-fast:streamGenerateContent", gemini),
                (
                    "/v1beta/models/veo-3.1-fast-generate-preview:predictLongRunning",
                    {
                        "instances": [
                            {
                                "prompt": "ocean",
                                "image": {"fileUri": image, "mimeType": "image/png"},
                            }
                        ]
                    },
                ),
            ):
                with self.subTest(path=path, model=payload.get("model", path)):
                    resp = client.post(path, json=payload)
                    self.assertEqual(resp.status_code, 410)
            load.assert_not_awaited()
        handler.handle_generation.assert_not_called()

    def test_openai_chat_completions_returns_http_410_for_deprecated_model_stream_and_non_stream(
        self,
    ):
        handler = _make_stub_handler()
        client = self._build_test_client(handler)

        for model_name, expected_replacement in (
            ("veo-3.1-fast", "omni-1.2-flash"),
            ("Veo 3.1 - Quality", "omni-1.2-flash"),
            ("Omni 1.1 Flash", "omni-1.2-flash"),
            ("veo-3.1-lite-extend", "omni-1.2-flash-extend"),
        ):
            for stream in (False, True):
                with self.subTest(model=model_name, stream=stream):
                    resp = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": model_name,
                            "messages": [{"role": "user", "content": "ocean wave"}],
                            "stream": stream,
                        },
                    )
                    self.assertEqual(resp.status_code, 410)
                    self.assertIn("application/json", resp.headers.get("content-type", ""))
                    body = resp.json()
                    self.assertEqual(body["error"]["type"], "invalid_request_error")
                    self.assertEqual(body["error"]["code"], "model_deprecated")
                    self.assertIn("DEPRECATED_MODEL_KEY", body["error"]["message"])
                    self.assertIn(expected_replacement, body["error"]["message"])

        handler.handle_generation.assert_not_called()

    def test_gemini_generate_and_stream_return_http_410_with_failed_precondition(self):
        handler = _make_stub_handler()
        client = self._build_test_client(handler)

        payload = {
            "contents": [{"role": "user", "parts": [{"text": "ocean wave"}]}],
        }
        for path in (
            "/v1beta/models/veo-3.1-fast:generateContent",
            "/v1beta/models/veo-3.1-fast:streamGenerateContent",
            "/v1beta/models/veo-3.1-fast:streamGenerateContent?alt=sse",
            "/models/veo-3.1-quality:generateContent",
            "/v1beta/models/veo-3.1-lite-extend:generateContent",
        ):
            with self.subTest(path=path):
                resp = client.post(path, json=payload)
                self.assertEqual(resp.status_code, 410)
                self.assertIn("application/json", resp.headers.get("content-type", ""))
                body = resp.json()
                self.assertEqual(body["error"]["code"], 410)
                self.assertEqual(body["error"]["status"], "FAILED_PRECONDITION")
                self.assertIn("DEPRECATED_MODEL_KEY", body["error"]["message"])
                expected_replacement = (
                    "omni-1.2-flash-extend" if "extend" in path else "omni-1.2-flash"
                )
                self.assertIn(expected_replacement, body["error"]["message"])

        handler.handle_generation.assert_not_called()

    def test_predict_long_running_rejects_retired_and_preserves_active_local_video_ops(
        self,
    ):
        handler = _make_stub_handler()
        client = self._build_test_client(handler)

        with patch(
            "src.services.local_video_ops.local_video_ops.start_local_operation",
            new=AsyncMock(return_value={"name": "operations/local-1", "done": False}),
        ) as start_op:
            retired_resp = client.post(
                "/v1beta/models/veo-3.1-fast-generate-preview:predictLongRunning",
                json={"instances": [{"prompt": "ocean wave"}]},
            )
            self.assertEqual(retired_resp.status_code, 410)
            self.assertEqual(retired_resp.json()["error"]["status"], "FAILED_PRECONDITION")
            start_op.assert_not_awaited()

            active_resp = client.post(
                "/v1beta/models/Omni 1.2 Flash:predictLongRunning",
                json={"instances": [{"prompt": "ocean wave"}]},
            )
            self.assertEqual(active_resp.status_code, 200)
            self.assertEqual(active_resp.json(), {"name": "operations/local-1", "done": False})
            start_op.assert_awaited_once()

    async def test_get_gemini_model_returns_410_for_deprecated_and_404_for_unknown(self):
        for retired_model in (
            "veo-3.1-fast",
            "Veo 3.1 - Fast",
            "Omni 1.1 Flash",
            "veo-3.1-lite-extend",
        ):
            with self.subTest(model=retired_model):
                response = await api_routes.get_gemini_model(retired_model, api_key="test")
                self.assertEqual(response.status_code, 410)
                body = json.loads(response.body.decode("utf-8"))
                self.assertEqual(body["error"]["code"], 410)
                self.assertEqual(body["error"]["status"], "FAILED_PRECONDITION")
                self.assertIn("DEPRECATED_MODEL_KEY", body["error"]["message"])

        active_res = await api_routes.get_gemini_model("Omni 1.2 Flash", api_key="test")
        self.assertIsInstance(active_res, dict)
        self.assertEqual(active_res["displayName"], "Omni 1.2 Flash")
        self.assertIn("predictLongRunning", active_res["supportedGenerationMethods"])

        missing_res = await api_routes.get_gemini_model("nonexistent-model-xyz", api_key="test")
        self.assertEqual(missing_res.status_code, 404)

    def test_explicit_deprecated_metadata_on_model_config_is_respected(self):
        synthetic_id = "__test_explicit_deprecated_model__"
        MODEL_CONFIG[synthetic_id] = {
            "type": "video",
            "video_type": "t2v",
            "model_key": "macaron_cookie_t2v_8s",
            "listed": False,
            "deprecated": True,
            "replacement": "custom-replacement",
        }
        try:
            msg = api_routes._get_deprecated_model_error(synthetic_id)
            self.assertIsNotNone(msg)
            self.assertIn("DEPRECATED_MODEL_KEY", msg)
            self.assertIn("custom-replacement", msg)
            self.assertNotIn(
                synthetic_id,
                {item["id"] for item in api_routes._get_internal_openai_model_catalog()},
            )
        finally:
            MODEL_CONFIG.pop(synthetic_id, None)


if __name__ == "__main__":
    unittest.main()
