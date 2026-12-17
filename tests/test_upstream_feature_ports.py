"""Unit tests covering all 6 ported upstream features from TheSmallHanCat/flow2api."""

import base64
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.api import routes
from src.core.model_resolver import get_friendly_model_aliases, resolve_model_name
from src.services.flow_client import FlowClient
from src.services.generation_handler import MODEL_CONFIG


class TestBootstrapCacheAndXsrfCookieRefresh(unittest.IsolatedAsyncioTestCase):
    async def test_bootstrap_is_cached_and_evicted_on_error(self):
        client = FlowClient(None)
        bootstrap_html = (
            'boq_labs-ai-sandbox-frontend_20261215.01_p0 '
            '"FdrFJe":"123456789" "SNlM0e":"AT_TOKEN_1"'
        )
        ok_frame = ')]}\'\n100\n[["wrb.fr","nzlxg","[100,2]",null,null,null,"generic"]]\n'
        client._load_flow_frontend_bootstrap = AsyncMock(return_value=bootstrap_html)
        client._make_text_request = AsyncMock(return_value=ok_frame)

        p1 = await client._call_flow_frontend_rpc(
            rpc_id="nzlxg",
            argument=[],
            cookie_header="SID=abc; __Secure-1PSID=def",
            timeout=30,
            project_id="p1",
        )
        p2 = await client._call_flow_frontend_rpc(
            rpc_id="nzlxg",
            argument=[],
            cookie_header="SID=abc; __Secure-1PSID=def",
            timeout=30,
            project_id="p1",
        )
        self.assertEqual(p1, [100, 2])
        self.assertEqual(p2, [100, 2])
        self.assertEqual(client._load_flow_frontend_bootstrap.await_count, 1)

        # Error evicts cache so next call reloads bootstrap
        client._make_text_request = AsyncMock(side_effect=RuntimeError("boom"))
        with self.assertRaises(RuntimeError):
            await client._call_flow_frontend_rpc(
                rpc_id="nzlxg",
                argument=[],
                cookie_header="SID=abc; __Secure-1PSID=def",
                timeout=30,
                project_id="p1",
            )
        self.assertEqual(len(client._get_bootstrap_cache()), 0)

    async def test_xsrf_retry_refreshes_cookie_header(self):
        client = FlowClient(None)
        bootstrap_html = (
            'boq_labs-ai-sandbox-frontend_20261215.01_p0 '
            '"FdrFJe":"123456789" "SNlM0e":"AT_OLD"'
        )
        xsrf_resp = ')]}\'\n[["xsrf","AT_NEW"]]\n'
        ok_frame = ')]}\'\n[["wrb.fr","nzlxg","[50,1]",null,null,null,"generic"]]\n'
        client._load_flow_frontend_bootstrap = AsyncMock(return_value=bootstrap_html)

        seen_headers = []

        async def fake_make_text_request(**kwargs):
            seen_headers.append(dict(kwargs["headers"]))
            if len(seen_headers) == 1:
                # Simulate Google rotating a cookie during the xsrf response
                kwargs["cookie_jar"].add_runtime_cookies(
                    {"ROTATED": "newval"}, kwargs["url"]
                )
                return xsrf_resp
            return ok_frame

        client._make_text_request = AsyncMock(side_effect=fake_make_text_request)
        payload = await client._call_flow_frontend_rpc(
            rpc_id="nzlxg",
            argument=[],
            cookie_header="SID=abc",
            timeout=30,
            project_id="p1",
        )
        self.assertEqual(payload, [50, 1])
        self.assertEqual(len(seen_headers), 2)
        self.assertIn("ROTATED=newval", seen_headers[1]["Cookie"])


class TestOmni360pAnd8KAndCanonicalModels(unittest.TestCase):
    def test_omni_360p_extend_and_suffix_aliases(self):
        req_360 = types.SimpleNamespace(
            generationConfig=types.SimpleNamespace(
                aspectRatio="9:16",
                imageSize="360p",
                videoConfig=types.SimpleNamespace(durationSeconds=5),
            )
        )
        resolved = resolve_model_name(
            "omni-1.2-flash-extend", request=req_360, model_config=MODEL_CONFIG
        )
        self.assertEqual(resolved, "omni_1_2_extend_360p_5s_portrait")
        self.assertEqual(
            MODEL_CONFIG[resolved]["model_key"], "macaron_cookie_extend_5s_360p"
        )
        self.assertIn("omni-1.2-flash-8s-landscape-360p", MODEL_CONFIG)
        self.assertIn("omni-1.2-flash-extend-6s-portrait-360p", MODEL_CONFIG)

    def test_8k_image_model_resolution(self):
        req_8k = types.SimpleNamespace(
            generationConfig=types.SimpleNamespace(aspectRatio="3:4", imageSize="8K")
        )
        resolved = resolve_model_name(
            "nano-banana-3", request=req_8k, model_config=MODEL_CONFIG
        )
        self.assertEqual(resolved, "nano-banana-3-three-four-8k")
        self.assertEqual(
            MODEL_CONFIG[resolved]["upsample"], "UPSAMPLE_IMAGE_RESOLUTION_E"
        )
        resolved_suffix = resolve_model_name(
            "gemini-3.1-flash-image-square-8k", model_config=MODEL_CONFIG
        )
        self.assertEqual(resolved_suffix, "gemini-3.1-flash-image-square-8k")
        self.assertEqual(
            MODEL_CONFIG[resolved_suffix]["upsample"], "UPSAMPLE_IMAGE_RESOLUTION_E"
        )

    def test_display_model_catalog_and_canonical_alias_compatibility(self):
        catalog = get_friendly_model_aliases()
        self.assertEqual(len(catalog), 12)
        expected = {
            "Nano Banana 3",
            "Nano Banana Pro",
            "Nano Banana 2.1",
            "Nano Banana 2 Lite",
            "Nano Banana 2",
            "Imagen 4",
            "Omni 1.2 Flash",
            "Omni 1.2 Flash Extend",
            "Omni 1.1 Flash",
            "Veo 3.1 - Lite",
            "Veo 3.1 - Fast",
            "Veo 3.1 - Quality",
        }
        self.assertEqual(set(catalog.keys()), expected)
        self.assertIn("8k", catalog["Nano Banana 3"])

        # Both display names and canonical hyphenated IDs resolve cleanly
        self.assertEqual(
            resolve_model_name("Nano Banana 3", model_config=MODEL_CONFIG),
            "nano-banana-3-landscape",
        )
        self.assertEqual(
            resolve_model_name("nano-banana-3", model_config=MODEL_CONFIG),
            "nano-banana-3-landscape",
        )
        self.assertEqual(
            resolve_model_name("Nano Banana Pro", model_config=MODEL_CONFIG),
            "gemini-3.0-pro-image-landscape",
        )
        self.assertEqual(
            resolve_model_name("Veo 3.1 - Fast", model_config=MODEL_CONFIG),
            "veo_3_1_t2v_fast_landscape",
        )
        self.assertEqual(
            resolve_model_name("veo-3.1-fast", model_config=MODEL_CONFIG),
            "veo_3_1_t2v_fast_landscape",
        )
        self.assertEqual(
            resolve_model_name("veo-3.1-fast-extend", model_config=MODEL_CONFIG),
            "veo_3_1_extend_fast",
        )
        self.assertEqual(
            resolve_model_name("Omni 1.2 Flash", model_config=MODEL_CONFIG),
            "omni_1_2_8s",
        )
        self.assertEqual(
            resolve_model_name("Omni 1.2 Flash Extend", model_config=MODEL_CONFIG),
            "omni_1_2_extend_8s",
        )

        # Gemini catalog advertises predictLongRunning for display video models
        omni_resource = routes._build_gemini_model_resource(
            "Omni 1.2 Flash", catalog["Omni 1.2 Flash"]
        )
        self.assertIn("predictLongRunning", omni_resource["supportedGenerationMethods"])
        omni_ext_resource = routes._build_gemini_model_resource(
            "Omni 1.2 Flash Extend", catalog["Omni 1.2 Flash Extend"]
        )
        self.assertIn("predictLongRunning", omni_ext_resource["supportedGenerationMethods"])


class Test8KUpsampleAndFlowEditorRpcs(unittest.IsolatedAsyncioTestCase):
    async def test_8k_upsample_uses_LcEY2c_and_polls_async_media(self):
        client = FlowClient(None)
        client._get_recaptcha_token = AsyncMock(return_value=("tok-8k", None))
        client._notify_browser_captcha_request_finished = AsyncMock()
        op_uuid = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
        client._current_rpc = AsyncMock(return_value=[[op_uuid]])
        client.get_media = AsyncMock(
            return_value={
                "image": {
                    "generatedImage": {
                        "fifeUrl": "https://flow-content.google/image/8k-final.png"
                    }
                }
            }
        )

        result = await client.upsample_image(
            at="at-1",
            project_id="11111111-2222-4333-8444-555555555555",
            media_id="99999999-2222-4333-8444-555555555555",
            target_resolution="UPSAMPLE_IMAGE_RESOLUTION_E",
            google_cookies="SID=1",
        )
        self.assertEqual(result, "https://flow-content.google/image/8k-final.png")
        call_kwargs = client._current_rpc.await_args.kwargs
        self.assertEqual(call_kwargs["rpc_id"], "LcEY2c")
        self.assertEqual(call_kwargs["argument"][1], 3)

    async def test_editor_rpc_normalizers_and_routes_mounted(self):
        client = FlowClient(None)
        segs = client._normalize_frontend_segments_response(
            [[[[10, 20, 300, 400], "cat", 1]]]
        )
        self.assertEqual(segs["frontendRpc"], "CsdYNb")
        self.assertEqual(segs["segments"][0]["label"], "cat")

        layers = client._normalize_frontend_layers_response(
            [[["foreground", None, "11111111-2222-4333-8444-555555555555", "https://lh3.googleusercontent.com/asb/x"]]]
        )
        self.assertEqual(layers["frontendRpc"], "b7qELb")
        self.assertEqual(layers["layers"][0]["name"], "foreground")
        self.assertTrue(layers["layers"][0]["url"].startswith("https://lh3.googleusercontent.com/"))

        svg = client._normalize_frontend_svg_response(
            ["<svg><rect/></svg>", [["bg", "image/svg+xml", None, "m1"]], None, None, None, None, None, "22222222-2222-4333-8444-555555555555"],
            fetch_mode=False,
        )
        self.assertEqual(svg["frontendRpc"], "NY6MHc")
        self.assertIn("<svg>", svg["svg"])

        from src.main import app

        paths = {getattr(r, "path", "") for r in app.routes}
        for expected_path in (
            "/v1/flow/images/segments",
            "/v1/flow/images/decompose-layers",
            "/v1/flow/images/svg",
            "/v1/flow/images/svg/{media_id}",
            "/v1/flow/images/upsample",
        ):
            self.assertIn(expected_path, paths)


if __name__ == "__main__":
    unittest.main()
