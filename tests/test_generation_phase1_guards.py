"""Phase 1 generation_handler guard tests covering PR #216, #222, #227, and local invariants."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.core.account_tiers import PAYGATE_TIER_ONE, PAYGATE_TIER_TWO
from src.services.generation_handler import (
    GenerationHandler,
    ImageResultError,
    MODEL_CONFIG,
    _is_active_flow_video_model_key,
)


def _make_handler(tier: str = PAYGATE_TIER_ONE, tokens=None):
    if tokens is None:
        tokens = [
            SimpleNamespace(
                id=1,
                email="pro@example.invalid",
                at="at-1",
                google_cookies="SID=1",
                user_paygate_tier=tier,
                image_concurrency=-1,
                video_concurrency=-1,
            )
        ]
    select_mock = (
        AsyncMock(side_effect=list(tokens))
        if len(tokens) > 1
        else AsyncMock(return_value=tokens[0])
    )
    load_balancer = SimpleNamespace(
        select_token=select_mock,
        release_pending=AsyncMock(),
        clear_quota_cooldown=MagicMock(),
    )
    token_manager = SimpleNamespace(
        ensure_valid_token=AsyncMock(side_effect=lambda t: t),
        ensure_project_exists=AsyncMock(return_value="proj-1"),
        record_error=AsyncMock(),
        record_usage=AsyncMock(),
        record_success=AsyncMock(),
    )
    flow_client = SimpleNamespace(
        clear_request_fingerprint=MagicMock(),
        prefill_remote_browser_pool=AsyncMock(),
        generate_image=AsyncMock(
            return_value=(
                {
                    "media": [
                        {
                            "name": "media-1",
                            "image": {
                                "generatedImage": {
                                    "fifeUrl": "https://example.invalid/image.png"
                                }
                            },
                        }
                    ]
                },
                "sess-1",
                {"generation_attempts": []},
            )
        ),
        upsample_image=AsyncMock(return_value="aW1hZ2U="),
        upload_image=AsyncMock(return_value="ref-1"),
    )
    db = SimpleNamespace(
        get_generation_config=AsyncMock(
            return_value=SimpleNamespace(
                auto_upscale_enabled=True,
                upscale_engine="lanczos3",
                image_fallback_attempts=1,
                video_fallback_attempts=1,
            )
        ),
        add_request_log=AsyncMock(return_value=1),
        update_request_log=AsyncMock(),
    )
    handler = GenerationHandler(
        flow_client=flow_client,
        token_manager=token_manager,
        load_balancer=load_balancer,
        db=db,
        concurrency_manager=None,
        proxy_manager=None,
    )
    handler.file_cache.download_and_cache = AsyncMock(return_value="cached.png")
    handler.file_cache.cache_base64_image = AsyncMock(return_value="cached_2k.png")
    return handler


class TestNative2KAndNB3Scoping(unittest.IsolatedAsyncioTestCase):
    def test_nb3_thinking_variants_map_to_beluga_thinking_med_and_scope_native_2k(self):
        for model_key, expected_level in (
            ("nano-banana-3-landscape", "med"),
            ("nano-banana-3-landscape-2k", "med"),
            ("nano-banana-3-thinking-low-landscape-2k", "low"),
            ("nano-banana-3-thinking-med-landscape-2k", "med"),
            ("nano-banana-3-thinking-high-landscape-2k", "high"),
            ("gemini-3.1-flash-image-thinking-low-landscape", "low"),
            ("gemini-3.1-flash-image-thinking-med-landscape-2k", "med"),
            ("gemini-3.1-flash-image-thinking-medium-landscape-2k", "medium"),
            ("gemini-3.1-flash-image-thinking-high-ultrawide-2k", "high"),
        ):
            with self.subTest(model=model_key):
                cfg = MODEL_CONFIG[model_key]
                self.assertEqual(cfg["model_name"], "BELUGA_THINKING_MED")
                self.assertEqual(cfg["thinking_level"], expected_level)
                self.assertTrue(cfg.get("native_2k"))

        for non_nb3_key, expected_model in (
            ("gemini-3.1-flash-image-landscape-2k", "BELUGA"),
            ("gemini-3.1-flash-lite-image-landscape-2k", "HARBOR_SEAL"),
            ("gemini-3.0-pro-image-landscape-2k", "GEM_PIX_2"),
            ("gemini-3.1-flash-image-thinking-minimal-landscape-2k", "BELUGA"),
        ):
            with self.subTest(model=non_nb3_key):
                cfg = MODEL_CONFIG[non_nb3_key]
                self.assertEqual(cfg["model_name"], expected_model)
                self.assertFalse(cfg.get("native_2k", False))

    async def test_nb3_2k_uses_native_2k_and_skips_upsample(self):
        handler = _make_handler(PAYGATE_TIER_ONE)
        chunks = [
            chunk
            async for chunk in handler.handle_generation(
                "gemini-3.1-flash-image-thinking-high-landscape-2k",
                "a lighthouse",
                stream=False,
            )
        ]
        self.assertNotIn("error", json.loads(chunks[-1]))
        kwargs = handler.flow_client.generate_image.await_args.kwargs
        self.assertEqual(kwargs["model_name"], "BELUGA_THINKING_MED")
        self.assertEqual(kwargs["thinking_level"], "high")
        self.assertEqual(kwargs["image_resolution"], "2k")
        handler.flow_client.upsample_image.assert_not_awaited()

    async def test_explicit_thinking_level_overrides_model_default(self):
        handler = _make_handler(PAYGATE_TIER_ONE)
        _ = [
            chunk
            async for chunk in handler.handle_generation(
                "gemini-3.1-flash-image-thinking-low-landscape",
                "a lighthouse",
                stream=False,
                thinking_level="high",
            )
        ]
        kwargs = handler.flow_client.generate_image.await_args.kwargs
        self.assertEqual(kwargs["model_name"], "BELUGA_THINKING_MED")
        self.assertEqual(kwargs["thinking_level"], "high")

    async def test_non_nb3_2k_does_not_use_native_2k_and_calls_upsample(self):
        for model_key in (
            "gemini-3.1-flash-image-landscape-2k",
            "gemini-3.1-flash-lite-image-landscape-2k",
            "gemini-3.0-pro-image-landscape-2k",
        ):
            with self.subTest(model=model_key):
                handler = _make_handler(PAYGATE_TIER_ONE)
                _ = [
                    chunk
                    async for chunk in handler.handle_generation(
                        model_key, "a mountain", stream=False
                    )
                ]
                gen_kwargs = handler.flow_client.generate_image.await_args.kwargs
                self.assertIsNone(gen_kwargs.get("image_resolution"))
                handler.flow_client.upsample_image.assert_awaited_once()

    async def test_accepted_native_2k_parse_failure_does_not_resubmit_or_penalize_token(self):
        token1 = SimpleNamespace(
            id=1,
            email="p1@example.invalid",
            at="at-1",
            google_cookies="SID=1",
            user_paygate_tier=PAYGATE_TIER_ONE,
            image_concurrency=-1,
            video_concurrency=-1,
        )
        token2 = SimpleNamespace(
            id=2,
            email="p2@example.invalid",
            at="at-2",
            google_cookies="SID=2",
            user_paygate_tier=PAYGATE_TIER_ONE,
            image_concurrency=-1,
            video_concurrency=-1,
        )
        handler = _make_handler(PAYGATE_TIER_ONE, tokens=[token1, token2])
        handler.flow_client.generate_image = AsyncMock(
            side_effect=ImageResultError(
                "Flow frontend image generation returned no downloadable media"
            )
        )

        chunks = [
            chunk
            async for chunk in handler.handle_generation(
                "nano-banana-3-landscape-2k", "a mountain", stream=False
            )
        ]

        payload = json.loads(chunks[-1])
        self.assertIn("no downloadable media", payload["error"]["message"])
        # Must NOT retry with 1K fallback and must NOT switch to backup account
        self.assertEqual(handler.flow_client.generate_image.await_count, 1)
        self.assertEqual(handler.load_balancer.select_token.await_count, 1)
        handler.flow_client.upsample_image.assert_not_awaited()
        handler.token_manager.record_error.assert_not_awaited()

    async def test_pre_acceptance_native_2k_error_falls_back_to_1k_and_upsample(self):
        handler = _make_handler(PAYGATE_TIER_ONE)
        handler.flow_client.generate_image = AsyncMock(
            side_effect=[
                RuntimeError("native 2k unsupported"),
                (
                    {
                        "media": [
                            {
                                "name": "media-1k",
                                "image": {
                                    "generatedImage": {
                                        "fifeUrl": "https://example.invalid/1k.png"
                                    }
                                },
                            }
                        ]
                    },
                    "sess-1k",
                    {"generation_attempts": []},
                ),
            ]
        )

        chunks = [
            chunk
            async for chunk in handler.handle_generation(
                "nano-banana-3-landscape-2k", "a mountain", stream=False
            )
        ]

        self.assertNotIn("error", json.loads(chunks[-1]))
        self.assertEqual(handler.flow_client.generate_image.await_count, 2)
        first_res = handler.flow_client.generate_image.await_args_list[0].kwargs[
            "image_resolution"
        ]
        second_res = handler.flow_client.generate_image.await_args_list[1].kwargs[
            "image_resolution"
        ]
        self.assertEqual(first_res, "2k")
        self.assertEqual(second_res, "1k")
        handler.flow_client.upsample_image.assert_awaited_once()

    async def test_native_2k_content_policy_refusal_does_not_fallback_to_1k(self):
        handler = _make_handler(PAYGATE_TIER_ONE)
        handler.flow_client.generate_image = AsyncMock(
            side_effect=RuntimeError("PUBLIC_ERROR_UNSAFE_GENERATION")
        )

        chunks = [
            chunk
            async for chunk in handler.handle_generation(
                "nano-banana-3-landscape-2k", "blocked", stream=False
            )
        ]

        payload = json.loads(chunks[-1])
        self.assertEqual(payload["error"]["status_code"], 400)
        self.assertEqual(payload["error"]["code"], "content_policy_violation")
        self.assertEqual(handler.flow_client.generate_image.await_count, 1)
        handler.token_manager.record_error.assert_not_awaited()


class TestDeprecatedVideoModelsFailFast410(unittest.IsolatedAsyncioTestCase):
    def test_active_video_key_helper_and_model_catalog_marking(self):
        self.assertTrue(_is_active_flow_video_model_key("macaron_cookie_t2v_8s"))
        self.assertTrue(_is_active_flow_video_model_key("macaron_cookie_extend_6s_360p"))
        self.assertTrue(_is_active_flow_video_model_key("veo_3_1_t2v_lite"))
        self.assertTrue(_is_active_flow_video_model_key("veo_3_1_i2v_lite"))
        self.assertTrue(_is_active_flow_video_model_key("veo_3_1_interpolation_lite"))
        self.assertFalse(_is_active_flow_video_model_key("veo_3_1_extend_lite_landscape"))
        self.assertFalse(_is_active_flow_video_model_key("veo_3_1_extension_lite"))
        self.assertFalse(_is_active_flow_video_model_key("veo_3_1_t2v_fast"))
        self.assertFalse(_is_active_flow_video_model_key("abra_t2v_8s"))
        self.assertFalse(_is_active_flow_video_model_key(""))

        for retired_id, expected_replacement in (
            ("veo_3_1_t2v_fast_landscape", "omni-1.2-flash"),
            ("veo_3_1_t2v_landscape", "omni-1.2-flash"),
            ("veo_3_1_r2v_fast", "omni-1.2-flash"),
            ("omni", "omni-1.2-flash"),
            ("veo_3_1_extend", "omni-1.2-flash-extend"),
            ("veo-3.1-fast-extend", "omni-1.2-flash-extend"),
            ("veo-3.1-quality-extend", "omni-1.2-flash-extend"),
            ("veo-3.1-lite-extend", "omni-1.2-flash-extend"),
        ):
            with self.subTest(model=retired_id):
                cfg = MODEL_CONFIG[retired_id]
                self.assertTrue(cfg.get("deprecated"))
                self.assertFalse(cfg.get("listed", True))
                self.assertEqual(cfg.get("replacement"), expected_replacement)

        for active_id in (
            "omni-1.2-flash",
            "omni-1.2-flash-extend",
            "omni_1_2_8s",
            "omni_1_2_extend_360p_5s_portrait",
            "veo_3_1_t2v_lite_landscape",
            "veo_3_1_i2v_lite_landscape",
            "veo_3_1_interpolation_lite_landscape",
            "nano-banana-3-landscape",
        ):
            with self.subTest(active=active_id):
                self.assertFalse(MODEL_CONFIG[active_id].get("deprecated", False))

    async def test_handle_generation_fails_fast_with_410_before_token_selection(self):
        handler = _make_handler(PAYGATE_TIER_TWO)
        chunks = [
            chunk
            async for chunk in handler.handle_generation(
                model="veo_3_1_t2v_fast_landscape",
                prompt="ocean wave",
                images=[b"fake-image"],
                stream=False,
            )
        ]

        self.assertEqual(len(chunks), 1)
        payload = json.loads(chunks[0])
        self.assertEqual(payload["error"]["status_code"], 410)
        self.assertEqual(payload["error"]["type"], "invalid_request_error")
        self.assertEqual(payload["error"]["code"], "model_deprecated")
        self.assertIn("DEPRECATED_MODEL_KEY", payload["error"]["message"])
        self.assertIn("omni-1.2-flash", payload["error"]["message"])
        handler.load_balancer.select_token.assert_not_awaited()
        handler.flow_client.upload_image.assert_not_awaited()
        handler.token_manager.record_error.assert_not_awaited()

    async def test_submit_gemini_video_fails_fast_on_deprecated_model_before_token_selection(self):
        handler = _make_handler(PAYGATE_TIER_TWO)
        with self.assertRaises(ValueError) as ctx:
            await handler.submit_gemini_video(
                "veo_3_1_t2v_fast_landscape", "ocean wave", []
            )
        self.assertIn("DEPRECATED_MODEL_KEY", str(ctx.exception))
        self.assertEqual(getattr(ctx.exception, "status_code", None), 410)
        handler.load_balancer.select_token.assert_not_awaited()
        handler.token_manager.record_error.assert_not_awaited()

    async def test_upstream_deprecated_model_key_exempt_from_token_error_count(self):
        deprecated_err = (
            "Flow frontend RPC rejected: rpc=YhhmEf, "
            "code=[3, None, [['type.googleapis.com/google.rpc.ErrorInfo', ['DEPRECATED_MODEL_KEY']]]]"
        )

        # Exception path
        handler_exc = _make_handler(PAYGATE_TIER_ONE)

        async def _raise_deprecated(*args, **kwargs):
            if False:
                yield ""
            raise RuntimeError(deprecated_err)

        with patch.object(
            handler_exc, "_handle_video_generation", side_effect=_raise_deprecated
        ):
            chunks = [
                chunk
                async for chunk in handler_exc.handle_generation(
                    "omni-1.2-flash", "ocean", stream=False
                )
            ]
        self.assertTrue(chunks)
        handler_exc.token_manager.record_error.assert_not_awaited()

        # Result-failure path
        handler_res = _make_handler(PAYGATE_TIER_ONE)

        async def _fail_result(*args, generation_result=None, **kwargs):
            handler_res._mark_generation_failed(
                generation_result, f"生成失败: {deprecated_err}"
            )
            yield handler_res._create_error_response(
                f"生成失败: {deprecated_err}", status_code=500
            )

        with patch.object(
            handler_res, "_handle_video_generation", side_effect=_fail_result
        ):
            chunks = [
                chunk
                async for chunk in handler_res.handle_generation(
                    "omni-1.2-flash", "ocean", stream=False
                )
            ]
        self.assertTrue(chunks)
        handler_res.token_manager.record_error.assert_not_awaited()

    async def test_account_fallback_switches_token_without_double_counting_record_error(self):
        token1 = SimpleNamespace(
            id=11,
            email="primary@example.invalid",
            at="at-11",
            google_cookies="SID=11",
            user_paygate_tier=PAYGATE_TIER_ONE,
            image_concurrency=-1,
            video_concurrency=-1,
        )
        token2 = SimpleNamespace(
            id=12,
            email="backup@example.invalid",
            at="at-12",
            google_cookies="SID=12",
            user_paygate_tier=PAYGATE_TIER_ONE,
            image_concurrency=-1,
            video_concurrency=-1,
        )
        handler = _make_handler(PAYGATE_TIER_ONE, tokens=[token1, token2])
        handler.flow_client.generate_image = AsyncMock(
            side_effect=[
                RuntimeError("HTTP Error 401: Unauthorized"),
                (
                    {
                        "media": [
                            {
                                "name": "media-ok",
                                "image": {
                                    "generatedImage": {
                                        "fifeUrl": "https://example.invalid/ok.png"
                                    }
                                },
                            }
                        ]
                    },
                    "sess-2",
                    {"generation_attempts": []},
                ),
            ]
        )

        chunks = [
            chunk
            async for chunk in handler.handle_generation(
                "gemini-3.1-flash-image-landscape", "sunset", stream=False
            )
        ]

        self.assertNotIn("error", json.loads(chunks[-1]))
        handler.token_manager.record_error.assert_awaited_once_with(11)
        handler.token_manager.record_usage.assert_awaited_once_with(12, is_video=False)
        handler.token_manager.record_success.assert_awaited_once_with(12)


if __name__ == "__main__":
    unittest.main()
