"""Unit tests for Phase 1 Flow RPC & model-resolver ports (#242, #216, #222, #227)."""

import types
import unittest
from unittest.mock import AsyncMock

from src.core.model_resolver import (
    RETIRED_FLOW_VIDEO_ALIASES,
    _is_active_flow_video_model_key,
    get_base_model_aliases,
    get_friendly_model_aliases,
    is_active_flow_video_alias,
    resolve_model_name,
)
from src.services.flow_client import FlowClient
from src.services.flow_current import (
    CurrentFlowClientMixin,
    ImageResultError,
    is_content_policy_error,
)
from src.services.generation_handler import MODEL_CONFIG


def _make_stub_client(max_retries: int = 3) -> FlowClient:
    client = FlowClient(None)
    client._get_runtime_config = lambda: types.SimpleNamespace(
        flow_max_retries=max_retries,
        flow_image_request_timeout=30,
        captcha_method="personal",
        video_captcha_method="personal",
    )
    client._frontend_cookie = AsyncMock(return_value="SID=1")
    client._resolve_flow_frontend_cookie_storage = AsyncMock(return_value="SID=1")
    client._get_recaptcha_token = AsyncMock(return_value=("rc-tok", None))
    client._notify_browser_captcha_request_finished = AsyncMock()
    client._notify_browser_captcha_error = AsyncMock()
    client._handle_retryable_generation_error = AsyncMock(return_value=True)
    return client


class ContentPolicyErrorTests(unittest.IsolatedAsyncioTestCase):
    def test_is_content_policy_error_detects_all_markers_case_insensitively(self):
        markers = (
            "PUBLIC_ERROR_UNSAFE_GENERATION",
            "public_error_prominent_people_filter_failed",
            "PUBLIC_ERROR_MINOR_DETECTED",
            "public_error_child_safety",
            "PUBLIC_ERROR_SEXUAL_CONTENT",
            "PUBLIC_ERROR_VIOLENCE",
            "PUBLIC_ERROR_HATE_SPEECH",
            "content_policy_violation",
        )
        for marker in markers:
            with self.subTest(marker=marker):
                self.assertTrue(
                    is_content_policy_error(RuntimeError(f"Flow rejected: {marker}"))
                )

        self.assertFalse(is_content_policy_error(RuntimeError("PUBLIC_ERROR_UNUSUAL_ACTIVITY")))
        self.assertFalse(is_content_policy_error(RuntimeError("HTTP 500 internal error")))
        self.assertFalse(is_content_policy_error(None))
        self.assertFalse(is_content_policy_error(""))

    async def test_generate_image_does_not_retry_content_policy_error(self):
        client = _make_stub_client(max_retries=3)
        client._current_rpc = AsyncMock(
            side_effect=RuntimeError("Flow RPC rejected: PUBLIC_ERROR_UNSAFE_GENERATION")
        )

        with self.assertRaises(RuntimeError) as ctx:
            await client.generate_image(
                at="at",
                project_id="proj-1",
                prompt="unsafe prompt",
                model_name="BELUGA_THINKING_MED",
                aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
                google_cookies="SID=1",
            )

        self.assertNotIsInstance(ctx.exception, ImageResultError)
        self.assertTrue(is_content_policy_error(ctx.exception))
        client._current_rpc.assert_awaited_once()
        client._handle_retryable_generation_error.assert_not_awaited()

    async def test_generate_video_does_not_retry_content_policy_error(self):
        client = _make_stub_client(max_retries=3)
        client._current_rpc = AsyncMock(
            side_effect=RuntimeError("Flow RPC rejected: PUBLIC_ERROR_CHILD_SAFETY")
        )

        with self.assertRaises(RuntimeError) as ctx:
            await client.generate_video_text(
                at="at",
                project_id="proj-1",
                prompt="unsafe video",
                model_key="macaron_cookie_t2v_8s",
                aspect_ratio="VIDEO_ASPECT_RATIO_LANDSCAPE",
                google_cookies="SID=1",
            )

        self.assertTrue(is_content_policy_error(ctx.exception))
        client._current_rpc.assert_awaited_once()
        client._handle_retryable_generation_error.assert_not_awaited()


class AcceptedImageResultErrorTests(unittest.IsolatedAsyncioTestCase):
    async def test_accepted_image_parse_failure_raises_image_result_error_without_retry(self):
        client = _make_stub_client(max_retries=3)
        client._current_rpc = AsyncMock(return_value=[[]])

        with self.assertRaises(ImageResultError) as ctx:
            await client.generate_image(
                at="at",
                project_id="proj-1",
                prompt="a mountain",
                model_name="BELUGA_THINKING_MED",
                aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
                google_cookies="SID=1",
                image_resolution="2k",
            )

        self.assertTrue(ctx.exception.outcome_unknown)
        self.assertTrue(ctx.exception.submission_uncertain)
        self.assertIn("no downloadable media", str(ctx.exception))
        client._current_rpc.assert_awaited_once()
        client._handle_retryable_generation_error.assert_not_awaited()

    async def test_accepted_signed_image_download_failure_raises_image_result_error_without_resubmit(
        self,
    ):
        client = _make_stub_client(max_retries=3)
        signed_url = "https://lh3.googleusercontent.com/asb/AEOJRH-signed"
        client._current_rpc = AsyncMock(
            return_value=[
                [
                    [
                        "11111111-2222-4333-8444-555555555555",
                        None,
                        "66666666-7777-4888-9999-aaaaaaaaaaaa",
                        None,
                        None,
                        [None, None, None, None, None, signed_url],
                    ]
                ]
            ]
        )
        client._inline_signed_frontend_images = AsyncMock(
            side_effect=RuntimeError("Failed to download signed Flow image after 3 attempts: timeout")
        )

        with self.assertRaises(ImageResultError) as ctx:
            await client.generate_image(
                at="at",
                project_id="proj-1",
                prompt="a mountain",
                model_name="BELUGA_THINKING_MED",
                aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
                google_cookies="SID=1",
                image_resolution="2k",
            )

        self.assertIn("Failed to download signed Flow image", str(ctx.exception))
        self.assertTrue(ctx.exception.outcome_unknown)
        self.assertEqual(
            [call.kwargs["rpc_id"] for call in client._current_rpc.await_args_list],
            ["ogiZ0b", "as29s"],
        )


class Nb3ThinkingAndNative2KScopingTests(unittest.IsolatedAsyncioTestCase):
    def test_current_image_models_excludes_retired_thinking_keys(self):
        self.assertIn("BELUGA", CurrentFlowClientMixin.CURRENT_IMAGE_MODELS)
        self.assertIn("BELUGA_THINKING_MED", CurrentFlowClientMixin.CURRENT_IMAGE_MODELS)
        self.assertIn("BELUGA_VERTEX", CurrentFlowClientMixin.CURRENT_IMAGE_MODELS)
        self.assertIn("HARBOR_SEAL", CurrentFlowClientMixin.CURRENT_IMAGE_MODELS)
        self.assertIn("GEM_PIX_2", CurrentFlowClientMixin.CURRENT_IMAGE_MODELS)
        self.assertNotIn("BELUGA_THINKING_LOW", CurrentFlowClientMixin.CURRENT_IMAGE_MODELS)
        self.assertNotIn("BELUGA_THINKING_HIGH", CurrentFlowClientMixin.CURRENT_IMAGE_MODELS)

    async def test_generate_image_rejects_retired_thinking_model_names(self):
        client = _make_stub_client(max_retries=1)
        for retired_model in ("BELUGA_THINKING_LOW", "BELUGA_THINKING_HIGH"):
            with self.subTest(model=retired_model):
                with self.assertRaises(ValueError):
                    await client.generate_image(
                        at="at",
                        project_id="proj-1",
                        prompt="cat",
                        model_name=retired_model,
                        aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
                        google_cookies="SID=1",
                    )

    async def test_native_2k_image_resolution_is_scoped_to_nb3(self):
        ok_payload = [
            [
                [
                    "11111111-2222-4333-8444-555555555555",
                    None,
                    "66666666-7777-4888-9999-aaaaaaaaaaaa",
                    None,
                    None,
                    [None, None, None, None, None, "https://storage.googleapis.com/x/image/ok.png"],
                ]
            ]
        ]

        # NB3 (BELUGA_THINKING_MED) forwards native 2k resolution slot [17] == 2
        nb3_client = _make_stub_client(max_retries=1)
        nb3_client._current_rpc = AsyncMock(return_value=ok_payload)
        await nb3_client.generate_image(
            at="at",
            project_id="proj-1",
            prompt="cat",
            model_name="BELUGA_THINKING_MED",
            aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
            google_cookies="SID=1",
            thinking_level="high",
            image_resolution="2k",
        )
        nb3_req = nb3_client._current_rpc.await_args.kwargs["argument"][1][0]
        self.assertEqual(nb3_req[5], "BELUGA_THINKING_MED")
        self.assertEqual(nb3_req[14], 4)
        self.assertEqual(nb3_req[17], 2)

        # Non-NB3 models drop image_resolution so ogiZ0b never gets native 2k for them
        for non_nb3 in ("BELUGA", "HARBOR_SEAL", "GEM_PIX_2"):
            with self.subTest(model=non_nb3):
                other_client = _make_stub_client(max_retries=1)
                other_client._current_rpc = AsyncMock(return_value=ok_payload)
                await other_client.generate_image(
                    at="at",
                    project_id="proj-1",
                    prompt="cat",
                    model_name=non_nb3,
                    aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
                    google_cookies="SID=1",
                    image_resolution="2k",
                )
                other_req = other_client._current_rpc.await_args.kwargs["argument"][1][0]
                self.assertEqual(other_req[5], non_nb3)
                self.assertEqual(len(other_req), 14)

    def test_resolver_supports_both_med_and_medium_thinking_catalog_keys(self):
        # Local MODEL_CONFIG uses -thinking-med-
        self.assertEqual(
            resolve_model_name("gemini-3.1-flash-image-thinking-medium", model_config=MODEL_CONFIG),
            "gemini-3.1-flash-image-thinking-med-landscape",
        )
        # Upstream-style catalog using -thinking-medium- also resolves cleanly
        upstream_catalog = {
            "gemini-3.1-flash-image-thinking-medium-landscape-2k": {
                "type": "image",
                "model_name": "BELUGA_THINKING_MED",
            }
        }
        req = types.SimpleNamespace(generationConfig={"imageConfig": {"imageSize": "2k"}})
        self.assertEqual(
            resolve_model_name(
                "gemini-3.1-flash-image-thinking-medium",
                request=req,
                model_config=upstream_catalog,
            ),
            "gemini-3.1-flash-image-thinking-medium-landscape-2k",
        )


class RetiredVideoModelResolverFilterTests(unittest.TestCase):
    def test_active_flow_video_model_key_helper(self):
        self.assertTrue(_is_active_flow_video_model_key("macaron_cookie_t2v_8s"))
        self.assertTrue(_is_active_flow_video_model_key("macaron_cookie_extend_6s_360p"))
        self.assertTrue(_is_active_flow_video_model_key("veo_3_1_t2v_lite"))
        self.assertTrue(_is_active_flow_video_model_key("veo_3_1_i2v_s_lite_4s_fl"))
        self.assertFalse(_is_active_flow_video_model_key("veo_3_1_t2v_fast"))
        self.assertFalse(_is_active_flow_video_model_key("veo_3_1_t2v"))
        self.assertFalse(_is_active_flow_video_model_key("veo_3_1_extension_lite"))
        self.assertFalse(_is_active_flow_video_model_key("veo_3_1_extend_lite_landscape"))
        self.assertFalse(_is_active_flow_video_model_key("abra_t2v_8s"))

    def test_base_model_aliases_exclude_retired_video_models(self):
        aliases = get_base_model_aliases()
        for active in (
            "omni-1.2-flash",
            "omni-1.2-flash-extend",
            "veo-3.1-lite",
            "Omni 1.2 Flash",
            "Omni 1.2 Flash Extend",
            "Veo 3.1 - Lite",
        ):
            self.assertIn(active, aliases)

        for retired in (
            "veo-3.1-fast",
            "veo-3.1-quality",
            "veo-3.1-fast-extend",
            "veo-3.1-quality-extend",
            "veo-3.1-lite-extend",
            "Omni 1.1 Flash",
            "Veo 3.1 - Fast",
            "Veo 3.1 - Quality",
            "veo_3_1_t2v_fast",
            "veo_3_1_extend_lite",
            "omni",
        ):
            self.assertNotIn(retired, aliases)
            self.assertIn(retired, RETIRED_FLOW_VIDEO_ALIASES)
            self.assertFalse(is_active_flow_video_alias(retired))

    def test_friendly_model_aliases_preserve_display_names_and_support_active_filtering(self):
        # Default preserves all 12 display names (commit 5ed69da invariant)
        full_catalog = get_friendly_model_aliases()
        self.assertEqual(len(full_catalog), 12)

        # Filtered mode omits retired video display entries while keeping active display names
        active_catalog = get_friendly_model_aliases(include_deprecated=False)
        self.assertEqual(
            set(active_catalog.keys()),
            {
                "Nano Banana 3",
                "Nano Banana Pro",
                "Nano Banana 2.1",
                "Nano Banana 2 Lite",
                "Nano Banana 2",
                "Imagen 4",
                "Omni 1.2 Flash",
                "Omni 1.2 Flash Extend",
                "Veo 3.1 - Lite",
            },
        )

    def test_retired_aliases_still_resolve_for_http_410_detection(self):
        self.assertEqual(
            resolve_model_name("veo-3.1-fast", model_config=MODEL_CONFIG),
            "veo_3_1_t2v_fast_landscape",
        )
        self.assertEqual(
            resolve_model_name("veo-3.1-quality", model_config=MODEL_CONFIG),
            "veo_3_1_t2v_landscape",
        )
        self.assertEqual(
            resolve_model_name("veo-3.1-lite-extend", model_config=MODEL_CONFIG),
            "veo_3_1_extend_lite",
        )
        self.assertEqual(
            resolve_model_name("Omni 1.1 Flash", model_config=MODEL_CONFIG),
            "omni",
        )


if __name__ == "__main__":
    unittest.main()
