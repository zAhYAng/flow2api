"""Unit tests for PR #240 + 0bb42b4 + 1e5e9a3 + 821562c cancellation-safe generation cleanup and terminal accounting."""

import asyncio
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import anyio

from src.core.database import Database
from src.core.models import Token
from src.services.generation_handler import GenerationHandler


IMAGE_MODEL = "gemini-3.1-flash-image-landscape"
VIDEO_MODEL = "omni-1.2-flash"


class GenerationPhase2DisconnectTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.token = SimpleNamespace(
            id=17,
            at="local",
            email="worker@example.invalid",
            user_paygate_tier="PAYGATE_TIER_TWO",
            video_concurrency=1,
            image_concurrency=-1,
        )
        self.manager = SimpleNamespace(
            ensure_valid_token=AsyncMock(return_value=self.token),
            ensure_project_exists=AsyncMock(return_value="project"),
            record_usage=AsyncMock(),
            record_success=AsyncMock(),
            record_error=AsyncMock(),
            persist_rotated_cookies=AsyncMock(),
        )
        self.balancer = SimpleNamespace(
            select_token=AsyncMock(return_value=self.token),
            release_pending=AsyncMock(),
            clear_cooldown_after_success=MagicMock(),
            release_quota_probe=MagicMock(),
        )
        self.client = SimpleNamespace(
            clear_request_fingerprint=MagicMock(),
            prefill_remote_browser_pool=AsyncMock(),
            generate_video_text=AsyncMock(
                return_value={
                    "direct_media": True,
                    "video_url": "https://example.invalid/out.mp4",
                }
            ),
        )
        self.handler = GenerationHandler(
            flow_client=self.client,
            token_manager=self.manager,
            load_balancer=self.balancer,
            db=None,
            concurrency_manager=None,
            proxy_manager=None,
        )
        self.handler._log_request = AsyncMock(return_value=42)
        self.handler._update_request_log_progress = AsyncMock()

    async def _consume(self, model, *, stream=True):
        return [
            part
            async for part in self.handler.handle_generation(model, "sample", stream=stream)
        ]

    async def test_cancel_between_usage_and_success_finishes_once(self):
        entered, finish = asyncio.Event(), asyncio.Event()

        async def settle(_):
            entered.set()
            await finish.wait()

        async def completed(*args, generation_result, **kwargs):
            self.handler._mark_generation_succeeded(generation_result)
            yield self.handler._create_stream_chunk("done", finish_reason="stop")

        self.manager.record_success.side_effect = settle
        self.handler._handle_image_generation = completed
        task = asyncio.create_task(self._consume(IMAGE_MODEL))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        await asyncio.sleep(0)
        finish.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.manager.record_usage.assert_awaited_once_with(17, is_video=False)
        self.manager.record_success.assert_awaited_once_with(17)
        self.balancer.release_pending.assert_awaited_once()
        self.assertEqual(self.handler._log_request.await_count, 2)
        self.assertEqual(self.handler._log_request.await_args.args[4], 200)

    async def test_invalid_token_finalizes_started_log(self):
        self.manager.ensure_valid_token.return_value = None
        await self._consume(IMAGE_MODEL)
        self.assertEqual(self.handler._log_request.await_count, 2)
        self.assertEqual(self.handler._log_request.await_args.args[4], 503)
        self.assertEqual(self.handler._log_request.await_args.kwargs["log_id"], 42)
        self.balancer.release_pending.assert_awaited_once()

    async def test_close_during_retry_notice_finishes_log(self):
        async def rejected(*args, **kwargs):
            raise RuntimeError("PUBLIC_ERROR_USER_QUOTA_REACHED")
            yield  # pragma: no cover

        self.manager.refresh_credits = AsyncMock(return_value=0)
        self.balancer.mark_quota_cooldown = MagicMock()
        self.balancer.update_quota_credit_baseline = MagicMock()
        self.handler._handle_image_generation = rejected
        gen = self.handler.handle_generation(IMAGE_MODEL, "sample", stream=True)
        async for _ in gen:
            if self.balancer.mark_quota_cooldown.called:
                await gen.aclose()
                break
        self.assertEqual(self.handler._log_request.await_count, 2)
        self.assertEqual(self.handler._log_request.await_args.args[4], 499)
        self.assertEqual(self.handler._log_request.await_args.kwargs["log_id"], 42)
        self.balancer.release_pending.assert_awaited_once()
        self.balancer.select_token.assert_awaited_once()

    async def test_cancel_during_initial_log_write_closes_the_same_log(self):
        started, finish = asyncio.Event(), asyncio.Event()

        async def write(*args, **kwargs):
            if kwargs.get("status_code") == 102:
                started.set()
                await finish.wait()
            return 42

        self.handler._log_request.side_effect = write
        task = asyncio.create_task(self._consume(IMAGE_MODEL))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        finish.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.handler._log_request.await_count, 2)
        self.assertEqual(self.handler._log_request.await_args.args[4], 499)
        self.assertEqual(self.handler._log_request.await_args.kwargs["log_id"], 42)
        self.balancer.select_token.assert_not_awaited()

    async def test_cancelled_polling_finishes_only_processing_video_tasks(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Database(os.path.join(folder, "jobs.db"), pool_connections=False)
            await db.init_db()
            self.token.id = await db.add_token(Token(st="local", email=self.token.email))
            self.handler.db = db
            for completed in (False, True):
                job_id = f"video-{completed}"
                self.client.generate_video_text.return_value = {
                    "operations": [{"operation": {"name": job_id}}]
                }
                polling = asyncio.Event()

                async def poll(*args, **kwargs):
                    if completed:
                        await db.update_task(
                            job_id, status="completed", result_urls=["result"]
                        )
                    polling.set()
                    await asyncio.Event().wait()
                    yield  # pragma: no cover

                self.handler._poll_video_result = poll
                task = asyncio.create_task(self._consume(VIDEO_MODEL, stream=False))
                await asyncio.wait_for(polling.wait(), 2)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                row = await db.get_task(job_id)
                if completed:
                    self.assertEqual(row.status, "completed")
                    self.assertEqual(row.result_urls, ["result"])
                    self.assertIsNone(row.error_message)
                else:
                    self.assertEqual(row.status, "failed")
                    self.assertIn("轮询", row.error_message)
                    self.assertIsNotNone(row.completed_at)
            await db.close()
        self.manager.record_error.assert_not_awaited()

    async def test_video_input_errors_survive_close_after_first_notice(self):
        for model, images, videos, notice in (
            (VIDEO_MODEL, [b"a"] * 11, None, "Omni 模型最多支持"),
            ("veo_3_1_interpolation_lite_landscape", None, None, "首尾帧模型需要"),
            ("omni-1.2-flash-extend", None, None, "视频续写需要提供"),
            (VIDEO_MODEL, None, [b"a", b"b"], "仅支持 1 个源视频"),
        ):
            with self.subTest(model=model, notice=notice):
                self.handler._log_request.reset_mock()
                gen = self.handler.handle_generation(
                    model, "sample", images=images, source_videos=videos, stream=True
                )
                async for part in gen:
                    if notice in part:
                        await gen.aclose()
                        break
                else:
                    self.fail("Expected an input validation notice")
                self.assertEqual(self.handler._log_request.await_count, 2)
                self.assertEqual(self.handler._log_request.await_args.args[4], 400)
                self.assertEqual(self.handler._log_request.await_args.kwargs["log_id"], 42)
        self.manager.record_error.assert_not_awaited()
        self.manager.record_usage.assert_not_awaited()

    async def test_video_poll_errors_survive_close_after_first_notice(self):
        self.handler.db = SimpleNamespace(
            create_task=AsyncMock(),
            update_task=AsyncMock(),
            interrupt_video_polling=AsyncMock(),
        )
        self.client.generate_video_text.return_value = {
            "operations": [{"operation": {"name": "job"}}]
        }
        for upstream, expected in (
            ("PUBLIC_ERROR_UNSAFE_GENERATION", 400),
            ("ERROR_RENDER_FAILED", 502),
            (TimeoutError("timeout"), 502),
        ):
            with self.subTest(upstream=upstream):
                self.handler._log_request.reset_mock()
                self.manager.record_error.reset_mock()
                failure = {
                    "status": "MEDIA_GENERATION_STATUS_FAILED",
                    "operation": {
                        "name": "job",
                        "error": {"code": str(upstream), "message": "failed"},
                    },
                }
                self.client.check_video_status = AsyncMock(
                    side_effect=upstream if isinstance(upstream, Exception) else None,
                    return_value={"operations": [failure]},
                )
                with patch(
                    "src.services.generation_handler.asyncio.sleep",
                    new_callable=AsyncMock,
                ):
                    gen = self.handler.handle_generation(VIDEO_MODEL, "sample", stream=True)
                    async for part in gen:
                        if "错误:" in part:
                            await gen.aclose()
                            break
                    else:
                        self.fail("Expected a poll failure notice")
                self.assertEqual(self.handler._log_request.await_count, 2)
                self.assertEqual(self.handler._log_request.await_args.args[4], expected)
                self.assertEqual(
                    self.manager.record_error.await_count,
                    int(upstream == "ERROR_RENDER_FAILED"),
                )
        self.manager.record_usage.assert_not_awaited()

    async def test_direct_video_records_one_usage_and_log(self):
        await self._consume(VIDEO_MODEL, stream=False)
        self.client.generate_video_text.assert_awaited_once()
        self.manager.record_usage.assert_awaited_once_with(17, is_video=True)
        self.manager.record_success.assert_awaited_once_with(17)
        self.handler._log_request.assert_awaited_once()
        self.assertEqual(self.handler._log_request.await_args.args[4], 200)

    async def test_optional_cookie_persistence_failure_does_not_fail_job(self):
        self.manager.persist_rotated_cookies = AsyncMock(
            side_effect=RuntimeError("db busy during cookie save")
        )
        chunks = await self._consume(VIDEO_MODEL, stream=False)
        self.assertEqual(len(chunks), 1)
        self.assertNotIn("error", json.loads(chunks[0]))
        self.manager.record_usage.assert_awaited_once_with(17, is_video=True)
        self.assertEqual(self.handler._log_request.await_args.args[4], 200)

    async def test_early_stream_close_closes_nested_generator_and_shields_cleanup(self):
        inner_closed = False
        release_done = False

        async def slow_release(*args, **kwargs):
            nonlocal release_done
            await asyncio.sleep(0.02)
            release_done = True

        self.balancer.release_pending = AsyncMock(side_effect=slow_release)

        async def nested_image(*args, **kwargs):
            nonlocal inner_closed
            try:
                yield self.handler._create_stream_chunk("progress-1")
                await asyncio.sleep(10.0)
                yield self.handler._create_stream_chunk("never", finish_reason="stop")
            finally:
                inner_closed = True

        self.handler._handle_image_generation = nested_image

        # Simulate Starlette/anyio level-triggered cancel scope during cleanup
        gen = self.handler.handle_generation(IMAGE_MODEL, "sample", stream=True)
        seen_progress = False
        async for chunk in gen:
            if "progress-1" in chunk:
                seen_progress = True
                break
        self.assertTrue(seen_progress)

        with anyio.CancelScope() as scope:
            scope.cancel()
            with anyio.CancelScope(shield=True):
                await gen.aclose()

        self.assertTrue(inner_closed)
        self.assertTrue(release_done)
        self.manager.record_error.assert_not_awaited()
        self.assertEqual(self.handler._log_request.await_args.args[4], 499)
        self.assertEqual(self.handler._log_request.await_args.kwargs["status_text"], "cancelled")

    async def test_stream_close_right_after_terminal_success_chunk_records_200(self):
        async def ok_image(*args, generation_result, **kwargs):
            self.handler._mark_generation_succeeded(generation_result)
            yield self.handler._create_stream_chunk("![img](http://ok)", finish_reason="stop")

        self.handler._handle_image_generation = ok_image
        gen = self.handler.handle_generation(IMAGE_MODEL, "sample", stream=True)
        async for chunk in gen:
            if "http://ok" in chunk:
                await gen.aclose()
                break

        self.manager.record_usage.assert_awaited_once_with(17, is_video=False)
        self.manager.record_success.assert_awaited_once_with(17)
        self.assertEqual(self.handler._log_request.await_args.args[4], 200)
        self.assertEqual(self.handler._log_request.await_args.kwargs["status_text"], "completed")


if __name__ == "__main__":
    unittest.main()
