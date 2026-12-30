"""Unit tests for PR #238 + 821562c per-model daily quota failover, probe leases, and stale-balance guards."""

import asyncio
import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.services.generation_handler import GenerationHandler
from src.services.load_balancer import (
    PER_MODEL_QUOTA_COOLDOWN_SECONDS,
    QUOTA_PROBE_INTERVAL_SECONDS,
    LoadBalancer,
)


PER_MODEL_QUOTA_ERROR = (
    "Flow frontend RPC rejected: rpc=ogiZ0b, "
    "error=PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED"
)
NB3_MODEL = "nano-banana-3-landscape"
NB3_THINKING_VARIANT = "gemini-3.1-flash-image-thinking-low-portrait"
OTHER_IMAGE_MODEL = "gemini-3.0-pro-image-landscape"
VEO_I2V_MODEL = "veo_3_1_i2v_lite_landscape"
OMNI_MODEL = "omni-1.2-flash"
OMNI_EXTEND_MODEL = "omni-1.2-flash-extend"


def _make_token(token_id: int, credits: int = 1000):
    return SimpleNamespace(
        id=token_id,
        email=f"user{token_id}@example.com",
        at=f"at-{token_id}",
        google_cookies="OSID=valid-cookie",
        user_paygate_tier="PAYGATE_TIER_TWO",
        image_enabled=True,
        video_enabled=True,
        credits=credits,
        image_concurrency=-1,
        video_concurrency=-1,
        last_st_refresh_result=None,
    )


def _make_load_balancer(tokens):
    token_manager = MagicMock()
    token_manager.get_active_tokens = AsyncMock(return_value=tokens)
    token_manager.ensure_valid_token = AsyncMock(side_effect=lambda t: t)
    token_manager.ensure_project_exists = AsyncMock(
        side_effect=lambda tid: f"project-{tid}"
    )
    token_manager.needs_at_refresh = MagicMock(return_value=False)
    token_manager.record_error = AsyncMock()
    token_manager.record_usage = AsyncMock()
    token_manager.record_success = AsyncMock()
    token_manager.refresh_credits = AsyncMock(return_value=50)

    lb = LoadBalancer(token_manager)
    lb._check_extension_route = AsyncMock(return_value=(True, ""))
    return lb, token_manager


def _make_handler(tokens):
    lb, token_manager = _make_load_balancer(tokens)
    handler = GenerationHandler.__new__(GenerationHandler)
    handler.token_manager = token_manager
    handler.load_balancer = lb
    handler.flow_client = MagicMock()
    handler.flow_client.clear_request_fingerprint = MagicMock()
    handler.flow_client.prefill_remote_browser_pool = AsyncMock()
    handler.flow_client.upload_image = AsyncMock(
        side_effect=lambda *args, **kwargs: f"media-{kwargs.get('token_id')}"
    )
    handler.concurrency_manager = None
    handler.proxy_manager = None
    handler.db = None
    handler._log_request = AsyncMock(return_value=1)
    handler._update_request_log_progress = AsyncMock()
    return handler, lb, token_manager


class QuotaErrorDetectionAndNonBanTests(unittest.IsolatedAsyncioTestCase):
    def test_detects_all_quota_error_markers_and_skips_token_error_count(self):
        handler, _, _ = _make_handler([_make_token(1)])
        quota_errors = [
            "Flow RPC failed: PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED",
            "Flow RPC failed: PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED_UPGRADEABLE",
            "upstream error: DAILY_QUOTA_REACHED",
            "upstream error: USER_QUOTA_REACHED",
            "quota exceeded: PER_MODEL_DAILY_QUOTA",
            "Flow RPC failed: PUBLIC_ERROR_USER_QUOTA_REACHED",
        ]
        for msg in quota_errors:
            with self.subTest(msg=msg):
                err = RuntimeError(msg)
                self.assertTrue(handler._is_quota_exhausted_error(err))
                self.assertFalse(handler._should_count_token_error(err))
                self.assertFalse(handler._should_count_token_error(msg))

        self.assertTrue(
            handler._is_per_model_daily_quota_error(
                RuntimeError("PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED")
            )
        )
        self.assertTrue(
            handler._is_per_model_daily_quota_error(RuntimeError("DAILY_QUOTA_REACHED"))
        )
        self.assertTrue(
            handler._is_per_model_daily_quota_error(
                RuntimeError("PER_MODEL_DAILY_QUOTA")
            )
        )
        self.assertFalse(
            handler._is_per_model_daily_quota_error(
                RuntimeError("PUBLIC_ERROR_USER_QUOTA_REACHED")
            )
        )

    async def test_per_model_daily_quota_never_increments_token_error_count(self):
        handler, _, token_manager = _make_handler([_make_token(1)])

        for raised in (True, False):
            for err_text in (
                "PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED",
                "DAILY_QUOTA_REACHED",
                "USER_QUOTA_REACHED",
                "PER_MODEL_DAILY_QUOTA",
            ):
                with self.subTest(raised=raised, err_text=err_text):
                    token_manager.record_error.reset_mock()
                    handler.load_balancer.clear_token_quota_exhausted(1)

                    async def fake_image(
                        token, *args, generation_result=None, **kwargs
                    ):
                        if raised:
                            raise RuntimeError(err_text)
                        handler._mark_generation_failed(generation_result, err_text)
                        yield handler._create_error_response(err_text)

                    handler._handle_image_generation = fake_image
                    with patch(
                        "src.services.generation_handler.record_generation_result"
                    ):
                        chunks = [
                            c
                            async for c in handler.handle_generation(
                                NB3_MODEL, "prompt", stream=False
                            )
                        ]
                    self.assertIn("error", json.loads(chunks[-1]))
                    token_manager.record_error.assert_not_awaited()


class PerModelFailoverAndRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_success_on_other_model_does_not_clear_exhausted_model_bucket(self):
        handler, lb, _ = _make_handler([_make_token(1)])
        lb.mark_token_quota_exhausted(1, "image", model=NB3_MODEL)

        async def ok_image(token, *args, generation_result=None, **kwargs):
            handler._mark_generation_succeeded(generation_result)
            yield handler._create_completion_response("http://img-pro")

        handler._handle_image_generation = ok_image
        with patch("src.services.generation_handler.record_generation_result"):
            chunks = [
                c
                async for c in handler.handle_generation(
                    OTHER_IMAGE_MODEL, "mountain", stream=False
                )
            ]

        self.assertIn("http://img-pro", chunks[-1])
        self.assertTrue(lb.is_token_quota_exhausted(1, "image", model=NB3_MODEL))

    async def test_automatic_failover_on_per_model_daily_quota_reached(self):
        handler, lb, token_manager = _make_handler([_make_token(1), _make_token(2)])
        attempted = []

        async def fake_image(token, *args, generation_result=None, **kwargs):
            attempted.append(token.id)
            if token.id == 1:
                raise RuntimeError(PER_MODEL_QUOTA_ERROR)
            handler._mark_generation_succeeded(generation_result)
            yield handler._create_completion_response(f"http://img-{token.id}")

        handler._handle_image_generation = fake_image
        with patch("src.services.generation_handler.record_generation_result"), patch(
            "src.services.load_balancer.random.random", side_effect=[0.1, 0.9] * 4
        ):
            chunks = [
                c
                async for c in handler.handle_generation(
                    NB3_MODEL, "a cat", stream=False
                )
            ]

        self.assertEqual(attempted, [1, 2])
        self.assertIn("http://img-2", chunks[-1])
        self.assertNotIn("error", json.loads(chunks[-1]))
        token_manager.record_error.assert_not_awaited()
        token_manager.refresh_credits.assert_not_awaited()
        self.assertTrue(lb.is_token_quota_exhausted(1, "image", model=NB3_MODEL))
        self.assertFalse(lb.is_token_quota_exhausted(2, "image", model=NB3_MODEL))

        # Subsequent request on same model family goes directly to token 2
        attempted.clear()
        with patch("src.services.generation_handler.record_generation_result"), patch(
            "src.services.load_balancer.random.random", side_effect=[0.1, 0.9] * 4
        ):
            chunks2 = [
                c
                async for c in handler.handle_generation(
                    NB3_THINKING_VARIANT, "another cat", stream=False
                )
            ]
        self.assertEqual(attempted, [2])
        self.assertIn("http://img-2", chunks2[-1])

    async def test_probe_fallback_and_clearing_on_success(self):
        handler, lb, _ = _make_handler([_make_token(1), _make_token(2)])
        attempted = []
        fail_all = True

        async def fake_image(token, *args, generation_result=None, **kwargs):
            attempted.append(token.id)
            if fail_all:
                raise RuntimeError(PER_MODEL_QUOTA_ERROR)
            handler._mark_generation_succeeded(generation_result)
            yield handler._create_completion_response(f"http://recovered-{token.id}")

        handler._handle_image_generation = fake_image

        # Request 1 exhausts both tokens
        with patch("src.services.generation_handler.record_generation_result"):
            chunks1 = [
                c
                async for c in handler.handle_generation(
                    NB3_MODEL, "first", stream=False
                )
            ]
        self.assertEqual(sorted(attempted), [1, 2])
        self.assertIn("error", json.loads(chunks1[-1]))

        # Request 2 before probe interval fails fast without hitting either token
        attempted.clear()
        with patch("src.services.generation_handler.record_generation_result"):
            chunks2 = [
                c
                async for c in handler.handle_generation(
                    NB3_MODEL, "second", stream=False
                )
            ]
        self.assertEqual(attempted, [])
        err2 = json.loads(chunks2[-1])["error"]
        self.assertEqual(err2["status_code"], 503)
        self.assertIn(NB3_MODEL, err2["message"])

        # Advance last-probe timestamp past QUOTA_PROBE_INTERVAL_SECONDS
        for key in list(lb._quota_last_probe):
            lb._quota_last_probe[key] -= QUOTA_PROBE_INTERVAL_SECONDS + 5

        fail_all = False
        attempted.clear()
        with patch("src.services.generation_handler.record_generation_result"):
            chunks3 = [
                c
                async for c in handler.handle_generation(
                    NB3_MODEL, "probe", stream=False
                )
            ]
        self.assertEqual(len(attempted), 1)
        recovered_id = attempted[0]
        self.assertIn(f"http://recovered-{recovered_id}", chunks3[-1])
        self.assertFalse(
            lb.is_token_quota_exhausted(recovered_id, "image", model=NB3_MODEL)
        )
        self.assertFalse(
            lb.is_quota_probe_active(recovered_id, "image", model=NB3_MODEL)
        )


class PreUploadCooldownSkipTests(unittest.IsolatedAsyncioTestCase):
    async def test_image_pre_upload_guard_skips_upload_and_fails_over(self):
        handler, lb, token_manager = _make_handler([_make_token(1), _make_token(2)])
        uploaded_for_tokens = []

        async def fake_upload_image(*args, **kwargs):
            uploaded_for_tokens.append(kwargs.get("token_id"))
            return f"media-{kwargs.get('token_id')}"

        handler.flow_client.upload_image = AsyncMock(side_effect=fake_upload_image)
        handler.flow_client.generate_image = AsyncMock(
            return_value=(
                {
                    "media": [
                        {"image": {"generatedImage": {"fifeUrl": "http://img-ok"}}}
                    ]
                },
                "session-2",
                {},
            )
        )
        handler.file_cache = SimpleNamespace(
            download_and_cache=AsyncMock(return_value="cached.png")
        )
        handler._get_base_url = MagicMock(return_value="http://localhost:8000")

        async def mark_token_1_during_project_init(token_id):
            if token_id == 1:
                lb.mark_token_quota_exhausted(1, "image", model=NB3_MODEL)
            return f"project-{token_id}"

        token_manager.ensure_project_exists = AsyncMock(
            side_effect=mark_token_1_during_project_init
        )

        with patch("src.services.generation_handler.record_generation_result"), patch(
            "src.services.load_balancer.random.random", side_effect=[0.1, 0.9] * 4
        ):
            chunks = [
                c
                async for c in handler.handle_generation(
                    NB3_MODEL,
                    "edit this",
                    images=[b"ref-image-1", b"ref-image-2"],
                    stream=False,
                )
            ]

        self.assertEqual(uploaded_for_tokens, [2, 2])
        self.assertIn("http://img-ok", chunks[-1])
        token_manager.record_error.assert_not_awaited()

    async def test_video_pre_upload_guard_skips_upload_and_fails_over(self):
        handler, lb, token_manager = _make_handler([_make_token(1), _make_token(2)])
        uploaded_for_tokens = []

        async def fake_upload_image(*args, **kwargs):
            uploaded_for_tokens.append(kwargs.get("token_id"))
            return f"media-{kwargs.get('token_id')}"

        handler.flow_client.upload_image = AsyncMock(side_effect=fake_upload_image)
        handler.flow_client.generate_video_start_image = AsyncMock(
            return_value={
                "direct_media": True,
                "video_url": "http://vid-ok",
                "media_id": "mid-2",
            }
        )
        handler.file_cache = SimpleNamespace(
            download_and_cache=AsyncMock(return_value="cached.mp4")
        )
        handler._get_base_url = MagicMock(return_value="http://localhost:8000")

        async def mark_token_1_during_project_init(token_id):
            if token_id == 1:
                lb.mark_token_quota_exhausted(1, "video", model=VEO_I2V_MODEL)
            return f"project-{token_id}"

        token_manager.ensure_project_exists = AsyncMock(
            side_effect=mark_token_1_during_project_init
        )

        with patch("src.services.generation_handler.record_generation_result"), patch(
            "src.services.load_balancer.random.random", side_effect=[0.1, 0.9] * 4
        ):
            chunks = [
                c
                async for c in handler.handle_generation(
                    VEO_I2V_MODEL,
                    "animate frame",
                    images=[b"start-frame"],
                    stream=False,
                )
            ]

        self.assertEqual(uploaded_for_tokens, [2])
        self.assertIn("http://vid-ok", chunks[-1])
        token_manager.record_usage.assert_awaited_once_with(2, is_video=True)
        token_manager.record_success.assert_awaited_once_with(2)
        handler._log_request.assert_awaited_once()
        token_manager.record_error.assert_not_awaited()

    async def test_active_quota_probe_is_allowed_to_upload_reference_images(self):
        handler, lb, _ = _make_handler([_make_token(1)])
        uploaded_for_tokens = []

        async def fake_upload_image(*args, **kwargs):
            uploaded_for_tokens.append(kwargs.get("token_id"))
            return "media-1"

        handler.flow_client.upload_image = AsyncMock(side_effect=fake_upload_image)
        handler.flow_client.generate_image = AsyncMock(
            return_value=(
                {
                    "media": [
                        {"image": {"generatedImage": {"fifeUrl": "http://probe-ok"}}}
                    ]
                },
                "session-probe",
                {},
            )
        )
        handler.file_cache = SimpleNamespace(
            download_and_cache=AsyncMock(return_value="probe.png")
        )
        handler._get_base_url = MagicMock(return_value="http://localhost:8000")

        lb.mark_token_quota_exhausted(1, "image", model=NB3_MODEL)
        qkey = lb._quota_scope_key(1, "image", NB3_MODEL)
        lb._quota_last_probe[qkey] -= QUOTA_PROBE_INTERVAL_SECONDS + 5

        with patch("src.services.generation_handler.record_generation_result"):
            chunks = [
                c
                async for c in handler.handle_generation(
                    NB3_MODEL,
                    "probe with reference",
                    images=[b"ref-image"],
                    stream=False,
                )
            ]

        self.assertEqual(uploaded_for_tokens, [1])
        self.assertIn("http://probe-ok", chunks[-1])
        self.assertFalse(lb.is_token_quota_exhausted(1, "image", model=NB3_MODEL))

    async def test_pre_upload_skip_classifies_generic_vs_per_model_cooldown(self):
        handler, lb, _ = _make_handler([_make_token(1, credits=0)])
        handler.flow_client.upload_image = AsyncMock(return_value="media-1")

        async def mark_generic_during_project(token_id):
            lb.mark_quota_cooldown(token_id, "video", credits=0)
            return f"project-{token_id}"

        handler.token_manager.ensure_project_exists = AsyncMock(
            side_effect=mark_generic_during_project
        )

        with patch("src.services.generation_handler.record_generation_result"):
            chunks = [
                c
                async for c in handler.handle_generation(
                    VEO_I2V_MODEL,
                    "animate",
                    images=[b"start-frame"],
                    stream=False,
                )
            ]

        handler.flow_client.upload_image.assert_not_awaited()
        err_msg = json.loads(chunks[-1])["error"]["message"]
        self.assertIn("PUBLIC_ERROR_USER_QUOTA_REACHED", err_msg)
        self.assertNotIn("PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED", err_msg)
        self.assertNotIn("每日模型限额", err_msg)

        handler2, lb2, _ = _make_handler([_make_token(1)])
        handler2.flow_client.upload_image = AsyncMock(return_value="media-1")

        async def mark_per_model_during_project(token_id):
            lb2.mark_token_quota_exhausted(token_id, "video", model=VEO_I2V_MODEL)
            return f"project-{token_id}"

        handler2.token_manager.ensure_project_exists = AsyncMock(
            side_effect=mark_per_model_during_project
        )

        with patch("src.services.generation_handler.record_generation_result"):
            chunks2 = [
                c
                async for c in handler2.handle_generation(
                    VEO_I2V_MODEL,
                    "animate",
                    images=[b"start-frame"],
                    stream=False,
                )
            ]

        handler2.flow_client.upload_image.assert_not_awaited()
        err_msg2 = json.loads(chunks2[-1])["error"]["message"]
        self.assertIn("PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED", err_msg2)
        self.assertIn("每日模型限额", err_msg2)


class ProbeLeaseOwnershipTests(unittest.IsolatedAsyncioTestCase):
    def _due_probe(self, lb, model=NB3_MODEL):
        key = lb._quota_scope_key(1, "image", model)
        lb.mark_token_quota_exhausted(1, "image", model=model)
        lb._quota_last_probe[key] -= QUOTA_PROBE_INTERVAL_SECONDS + 5
        return key

    async def test_late_success_preserves_replacement_probe_and_new_account_limit(self):
        for probing in (False, True):
            with self.subTest(probing=probing):
                handler, lb, manager = _make_handler([_make_token(1)])
                if probing:
                    self._due_probe(lb)
                replacement = {}

                async def replace_limits(*args, **kwargs):
                    self._due_probe(lb)
                    await lb.select_token(
                        for_image_generation=True,
                        model=NB3_MODEL,
                        skip_quota_exhausted=True,
                        allow_quota_probe=True,
                        probe_lease_out=replacement,
                    )
                    lb.mark_quota_cooldown(1, "image")
                    lb.mark_risk_cooldown(1, "image")

                manager.record_success.side_effect = replace_limits

                async def image(*args, generation_result, **kwargs):
                    handler._mark_generation_succeeded(generation_result)
                    yield "ok"

                handler._handle_image_generation = image
                chunks = [
                    c async for c in handler.handle_generation(NB3_MODEL, "a", stream=False)
                ]
                self.assertEqual(chunks, ["ok"])
                self.assertEqual(
                    len(lb.get_token_quota_exhausted_keys(1, "image", model=NB3_MODEL)), 2
                )
                self.assertTrue(
                    lb.is_quota_probe_active(
                        1, "image", model=NB3_MODEL, lease_token=replacement["lease_token"]
                    )
                )
                self.assertNotIn((1, "image"), lb._risk_streak)

    async def test_old_balance_cannot_clear_new_cooldown_before_upload(self):
        token = _make_token(1, credits=1000)
        handler, lb, _ = _make_handler([token])
        lb.mark_quota_cooldown(1, "image", credits=0)
        with self.assertRaisesRegex(RuntimeError, "PUBLIC_ERROR_USER_QUOTA_REACHED"):
            handler._raise_if_token_quota_exhausted_before_upload(
                token, "image", model=NB3_MODEL
            )
        self.assertTrue(lb.is_token_quota_exhausted(1, "image"))

    async def test_probe_cannot_upload_after_account_quota_changes(self):
        handler, lb, manager = _make_handler([_make_token(1)])
        self._due_probe(lb)

        async def mark_account_limit(token_id):
            lb.mark_quota_cooldown(token_id, "image")
            return "project-1"

        manager.ensure_project_exists.side_effect = mark_account_limit
        chunks = [
            c
            async for c in handler.handle_generation(
                NB3_MODEL, "a", images=[b"ref"], stream=False
            )
        ]
        handler.flow_client.upload_image.assert_not_awaited()
        self.assertIn("error", json.loads(chunks[-1]))
        self.assertFalse(lb._quota_probe_inflight)

    async def test_cancel_at_selection_releases_pending_and_probe(self):
        handler, lb, _ = _make_handler([_make_token(1)])
        self._due_probe(lb)
        handler._update_request_log_progress.side_effect = asyncio.CancelledError
        with self.assertRaises(asyncio.CancelledError):
            async for _ in handler.handle_generation(
                NB3_MODEL, "a", stream=False
            ):
                self.fail("Unexpected response after cancellation")
        self.assertEqual(
            handler._update_request_log_progress.call_args.kwargs["status_text"],
            "token_selected",
        )
        self.assertFalse(lb._image_pending)
        self.assertFalse(lb._quota_probe_inflight)

    async def test_refresh_failure_releases_pending_and_probe(self):
        token = _make_token(1)
        handler, lb, manager = _make_handler([token])
        self._due_probe(lb)
        manager.ensure_valid_token.side_effect = [token, None]
        chunks = [
            c
            async for c in handler.handle_generation(NB3_MODEL, "a", stream=False)
        ]
        self.assertEqual(json.loads(chunks[-1])["error"]["status_code"], 503)
        self.assertFalse(lb._image_pending)
        self.assertFalse(lb._quota_probe_inflight)

    async def test_extend_quota_never_redirects_to_another_account(self):
        for cooled in (True, False):
            with self.subTest(cooled=cooled):
                handler, lb, _ = _make_handler([_make_token(1), _make_token(2)])
                handler._get_video_media_origin = AsyncMock(
                    return_value=(1, "original")
                )
                if cooled:
                    lb.mark_token_quota_exhausted(1, "video", model=OMNI_EXTEND_MODEL)
                submit = AsyncMock(side_effect=RuntimeError(PER_MODEL_QUOTA_ERROR))
                handler.flow_client.generate_video_extend = submit
                chunks = [
                    c
                    async for c in handler.handle_generation(
                        OMNI_EXTEND_MODEL, "a", stream=False, video_media_id="media"
                    )
                ]
                self.assertIn("error", json.loads(chunks[-1]))
                self.assertEqual(
                    [
                        (c.kwargs["token_id"], c.kwargs["project_id"])
                        for c in submit.await_args_list
                    ],
                    [] if cooled else [(1, "original")],
                )

    async def test_concurrent_request_cannot_piggyback_or_release_another_probe_lease(
        self,
    ):
        handler, lb, token_manager = _make_handler([_make_token(1), _make_token(2)])
        uploaded_for_tokens = []
        probe_lease_a = {}

        async def fake_upload_image(*args, **kwargs):
            uploaded_for_tokens.append(kwargs.get("token_id"))
            return f"media-{kwargs.get('token_id')}"

        handler.flow_client.upload_image = AsyncMock(side_effect=fake_upload_image)
        handler.flow_client.generate_image = AsyncMock(
            return_value=(
                {
                    "media": [
                        {"image": {"generatedImage": {"fifeUrl": "http://img-t2"}}}
                    ]
                },
                "session-2",
                {},
            )
        )
        handler.file_cache = SimpleNamespace(
            download_and_cache=AsyncMock(return_value="cached.png")
        )
        handler._get_base_url = MagicMock(return_value="http://localhost:8000")

        async def simulate_concurrent_cooldown_and_probe_a(token_id):
            if token_id == 1:
                lb.mark_token_quota_exhausted(1, "image", model=NB3_MODEL)
                qkey = lb._quota_scope_key(1, "image", NB3_MODEL)
                lb._quota_last_probe[qkey] -= QUOTA_PROBE_INTERVAL_SECONDS + 5
                probed = await lb.select_token(
                    for_image_generation=True,
                    model=NB3_MODEL,
                    exclude_token_ids={2},
                    skip_quota_exhausted=True,
                    allow_quota_probe=True,
                    probe_lease_out=probe_lease_a,
                )
                self.assertIsNotNone(probed)
                self.assertEqual(probed.id, 1)
                self.assertTrue(bool(probe_lease_a.get("lease_token")))
            return f"project-{token_id}"

        token_manager.ensure_project_exists = AsyncMock(
            side_effect=simulate_concurrent_cooldown_and_probe_a
        )

        with patch("src.services.generation_handler.record_generation_result"), patch(
            "src.services.load_balancer.random.random", side_effect=[0.1, 0.9] * 4
        ):
            chunks = [
                c
                async for c in handler.handle_generation(
                    NB3_MODEL,
                    "normal concurrent request",
                    images=[b"ref-img"],
                    stream=False,
                )
            ]

        self.assertEqual(uploaded_for_tokens, [2])
        self.assertIn("http://img-t2", chunks[-1])
        self.assertTrue(
            lb.is_quota_probe_active(
                1,
                "image",
                model=NB3_MODEL,
                lease_token=probe_lease_a["lease_token"],
            )
        )
        lb.release_quota_probe(
            1, "image", model=NB3_MODEL, lease_token="someone-elses-token"
        )
        self.assertTrue(
            lb.is_quota_probe_active(
                1,
                "image",
                model=NB3_MODEL,
                lease_token=probe_lease_a["lease_token"],
            )
        )
        lb.release_quota_probe(
            1, "image", model=NB3_MODEL, lease_token=probe_lease_a["lease_token"]
        )
        self.assertFalse(lb.is_quota_probe_active(1, "image", model=NB3_MODEL))

    async def test_generic_quota_records_immediate_cooldown_and_updates_credit_baseline(
        self,
    ):
        handler, lb, manager = _make_handler([_make_token(1, credits=100)])
        refresh_started = asyncio.Event()
        allow_refresh = asyncio.Event()

        async def slow_refresh(token_id, raise_on_error=False):
            refresh_started.set()
            await allow_refresh.wait()
            return 25

        manager.refresh_credits = AsyncMock(side_effect=slow_refresh)

        task = asyncio.create_task(
            handler._record_quota_cooldown(_make_token(1, credits=100), "image", NB3_MODEL, per_model=False)
        )
        await asyncio.wait_for(refresh_started.wait(), timeout=2.0)
        # Cooldown must already be visible BEFORE credit refresh returns
        self.assertTrue(lb.is_token_quota_exhausted(1, "image"))
        allow_refresh.set()
        await task
        # Baseline updated to 25: 25 stays cooled, 26 clears cooldown
        self.assertTrue(lb.is_token_quota_exhausted(1, "image", credits=25))
        self.assertFalse(lb.is_token_quota_exhausted(1, "image", credits=26))

    async def test_poll_quota_rejection_records_cooldown_without_resubmitting(self):
        handler, lb, _ = _make_handler([_make_token(1), _make_token(2)])
        handler.db = SimpleNamespace(
            create_task=AsyncMock(),
            update_task=AsyncMock(),
            interrupt_video_polling=AsyncMock(),
        )
        handler.flow_client.generate_video_text = AsyncMock(
            return_value={"operations": [{"operation": {"name": "op-quota-1"}}]}
        )
        handler.flow_client.check_video_status = AsyncMock(
            return_value={
                "operations": [
                    {
                        "status": "MEDIA_GENERATION_STATUS_FAILED",
                        "operation": {
                            "name": "op-quota-1",
                            "error": {
                                "code": "PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED",
                                "message": "daily model quota reached",
                            },
                        },
                    }
                ]
            }
        )
        with patch("src.services.generation_handler.asyncio.sleep", new_callable=AsyncMock):
            chunks = [
                c
                async for c in handler.handle_generation(
                    OMNI_MODEL, "ocean", stream=False
                )
            ]
        self.assertEqual(json.loads(chunks[-1])["error"]["status_code"], 502)
        # Accepted video must NOT be resubmitted to another account
        handler.flow_client.generate_video_text.assert_awaited_once()
        # Cooldown IS recorded on the token that ran the job
        used_token_id = handler.flow_client.generate_video_text.await_args.kwargs["token_id"]
        self.assertTrue(lb.is_token_quota_exhausted(used_token_id, "video", model=OMNI_MODEL))


if __name__ == "__main__":
    unittest.main()
