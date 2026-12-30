import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from src.core.account_tiers import PAYGATE_TIER_TWO
from src.services.generation_handler import GenerationHandler


class GenerationErrorAccountingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        token = SimpleNamespace(
            id=1,
            email="local@example.invalid",
            at="local",
            google_cookies="SID=1",
            user_paygate_tier=PAYGATE_TIER_TWO,
            image_concurrency=-1,
            video_concurrency=-1,
        )
        self.manager = SimpleNamespace(
            ensure_valid_token=AsyncMock(return_value=token),
            ensure_project_exists=AsyncMock(return_value="project"),
            record_error=AsyncMock(),
        )
        self.handler = GenerationHandler(
            flow_client=SimpleNamespace(
                clear_request_fingerprint=Mock(),
                prefill_remote_browser_pool=AsyncMock(),
            ),
            token_manager=self.manager,
            load_balancer=SimpleNamespace(
                select_token=AsyncMock(return_value=token),
                release_pending=AsyncMock(),
            ),
            db=None,
            concurrency_manager=None,
            proxy_manager=None,
        )
        self.handler._log_request = AsyncMock(return_value=1)
        self.handler._update_request_log_progress = AsyncMock()

    async def test_input_errors_keep_400_in_logs_without_counting_account_failures(
        self,
    ):
        validation_cases = [
            ("veo_3_1_interpolation_lite_landscape", None, None, "首尾帧模型需要"),
            ("veo_3_1_i2v_lite_landscape", [b"1", b"2"], None, "首尾帧模型需要"),
            (
                "omni-1.2-flash",
                [b"x"] * 11,
                None,
                "Omni 模型最多支持 10 张参考图",
            ),
            ("omni-1.2-flash-extend", None, None, "视频续写需要提供源视频"),
        ]
        for model, images, media_id, message in validation_cases:
            with self.subTest(model=model):
                self.manager.record_error.reset_mock()
                chunks = [
                    chunk
                    async for chunk in self.handler.handle_generation(
                        model,
                        "scene",
                        images=images,
                        video_media_id=media_id,
                        stream=False,
                    )
                ]
                error = json.loads(chunks[-1])["error"]
                self.assertIn(message, error["message"])
                self.assertEqual(error["status_code"], 400)
                self.assertEqual(self.handler._log_request.await_args.args[4], 400)
                self.manager.record_error.assert_not_awaited()

    async def test_transport_captcha_and_account_errors_on_both_failure_paths(self):
        cases = [
            (TimeoutError(), False),
            (ConnectionResetError(), False),
            (RuntimeError("Tunnel connection failed: 503 Service Unavailable"), False),
            (RuntimeError("curl: (6) Could not resolve host"), False),
            (RuntimeError("curl: (56) CONNECT tunnel failed"), False),
            (RuntimeError("curl: (28) Operation timed out"), False),
            (RuntimeError("2captcha balance exhausted"), False),
            (RuntimeError("Failed to obtain recaptcha token"), False),
            (RuntimeError("视频生成超时 (已轮询 100 次)"), False),
            (RuntimeError("HTTP Error 401: Unauthorized"), True),
            (RuntimeError("HTTP Error 403: Forbidden"), True),
            (RuntimeError("Unknown upstream error"), True),
        ]
        for error, should_count in cases:
            for raised in (True, False):
                if not raised and not str(error):
                    continue
                with self.subTest(error=repr(error), raised=raised):

                    async def fail(*args, **kwargs):
                        if raised:
                            raise error
                        self.handler._mark_generation_failed(
                            kwargs["generation_result"], str(error)
                        )
                        yield '{"error":"failed"}'

                    self.manager.record_error.reset_mock()
                    self.handler._handle_image_generation = fail
                    chunks = [
                        chunk
                        async for chunk in self.handler.handle_generation(
                            "nano-banana-3-landscape", "teapot", stream=False
                        )
                    ]
                    self.assertIn("error", json.loads(chunks[-1]))
                    self.assertEqual(
                        self.manager.record_error.await_count, int(should_count)
                    )

    async def test_polling_preserves_network_error_type_and_response_status(self):
        async def poll(token, project_id, *args, generation_result, **kwargs):
            async for event in self.handler._poll_video_result(
                token, project_id, [], False, generation_result=generation_result
            ):
                yield event

        self.handler._handle_video_generation = poll
        with patch(
            "src.services.generation_handler.asyncio.sleep", new_callable=AsyncMock
        ):
            for exc, count in (
                (TimeoutError(), 0),
                (ConnectionResetError(), 0),
                (RuntimeError("Unauthorized"), 1),
            ):
                with self.subTest(error=repr(exc)):
                    self.manager.record_error.reset_mock()
                    self.handler.flow_client.check_video_status = AsyncMock(
                        side_effect=exc
                    )
                    chunks = [
                        chunk
                        async for chunk in self.handler.handle_generation(
                            "veo_3_1_t2v_lite_landscape", "sea", stream=False
                        )
                    ]
                    self.assertEqual(
                        json.loads(chunks[-1])["error"]["status_code"], 502
                    )
                    self.assertEqual(self.manager.record_error.await_count, count)
                    self.assertEqual(self.handler._log_request.await_args.args[4], 502)


if __name__ == "__main__":
    unittest.main()
