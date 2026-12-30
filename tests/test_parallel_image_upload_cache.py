"""Unit tests for PR #239 + 821562c parallel reference image upload and L1/L2 SHA-256 media_id cache."""

import asyncio
import contextvars
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from src.core.database import Database
from src.core.models import Project, Token
from src.services import generation_handler as gh
from src.services.flow_frontend import FlowFrontendMixin
from src.services.generation_handler import GenerationHandler


def _make_token(
    token_id: int = 1,
    project_id: str = "proj-1",
    email: str = "u@example.com",
    login_account: str = "",
    google_cookies: str = "OSID=orig-cookie",
):
    return SimpleNamespace(
        id=token_id,
        email=email,
        login_account=login_account,
        st="frontend-initial",
        at="at-token",
        google_cookies=google_cookies,
        current_project_id=project_id,
        user_paygate_tier="PAYGATE_TIER_TWO",
        image_concurrency=-1,
        video_concurrency=-1,
    )


def _make_handler(*, db, flow_client=None):
    fc = flow_client or SimpleNamespace(
        upload_image=AsyncMock(return_value="media-default"),
        generate_image=AsyncMock(
            return_value=(
                {
                    "media": [
                        {
                            "name": "gen-media-1",
                            "image": {
                                "generatedImage": {"fifeUrl": "https://example.invalid/out.png"}
                            },
                        }
                    ]
                },
                "sess-1",
                {},
            )
        ),
        generate_video_start_end=AsyncMock(
            return_value={"direct_media": True, "video_url": "https://example.invalid/v.mp4"}
        ),
        generate_video_reference_images=AsyncMock(
            return_value={"direct_media": True, "video_url": "https://example.invalid/v.mp4"}
        ),
        upload_video=AsyncMock(return_value={"mediaId": "src-vid-1", "durationSeconds": 5.0}),
        generate_video_edit=AsyncMock(
            return_value={"direct_media": True, "video_url": "https://example.invalid/edit.mp4"}
        ),
        prefill_remote_browser_pool=AsyncMock(),
    )
    tm = SimpleNamespace(
        record_usage=AsyncMock(),
        record_success=AsyncMock(),
        record_error=AsyncMock(),
    )
    lb = SimpleNamespace(
        release_pending=AsyncMock(),
        clear_cooldown_after_success=Mock(),
    )
    handler = GenerationHandler(
        flow_client=fc,
        token_manager=tm,
        load_balancer=lb,
        db=db,
        concurrency_manager=None,
        proxy_manager=None,
    )
    handler.file_cache.download_and_cache = AsyncMock(return_value="cached.png")
    handler._update_request_log_progress = AsyncMock()
    return handler


class ParallelImageUploadCacheTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        gh._UPLOADED_IMAGE_CACHE.clear()
        gh._UPLOADED_IMAGE_INFLIGHT.clear()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmpdir.name) / "upload_cache.db")
        self.db = Database(db_path=self.db_path, pool_connections=False)
        await self.db.init_db()

    async def asyncTearDown(self):
        gh._UPLOADED_IMAGE_CACHE.clear()
        gh._UPLOADED_IMAGE_INFLIGHT.clear()
        self._tmpdir.cleanup()

    async def test_parallel_upload_runs_concurrently_and_preserves_order(self):
        token = _make_token(1, "proj-par")
        imgs = [f"img-{i}".encode() for i in range(4)]
        active = 0
        max_active = 0
        gate = asyncio.Event()

        async def slow_upload(at, image_bytes, aspect_ratio, **kwargs):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            if active >= 2:
                gate.set()
            await asyncio.sleep(0.03)
            active -= 1
            return f"mid-{image_bytes.decode()}"

        handler = _make_handler(db=self.db)
        handler.flow_client.upload_image = AsyncMock(side_effect=slow_upload)

        media_ids, hits, misses = await handler._upload_images_parallel(
            token=token,
            project_id="proj-par",
            images=imgs,
            aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
            concurrency_override=4,
        )
        self.assertGreaterEqual(max_active, 2)
        self.assertEqual(media_ids, [f"mid-img-{i}" for i in range(4)])
        self.assertEqual((hits, misses), (0, 4))

    def test_upload_concurrency_and_ttl_env_defaults_and_clamping(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLOW2API_UPLOAD_CONCURRENCY", None)
            os.environ.pop("FLOW2API_UPLOAD_CACHE_TTL_SECONDS", None)
            self.assertEqual(gh._get_upload_concurrency(), 4)
            self.assertEqual(gh._get_upload_cache_ttl_seconds(), 1800)

        with patch.dict(
            os.environ,
            {"FLOW2API_UPLOAD_CONCURRENCY": "99", "FLOW2API_UPLOAD_CACHE_TTL_SECONDS": "-5"},
        ):
            self.assertEqual(gh._get_upload_concurrency(), 8)
            self.assertEqual(gh._get_upload_cache_ttl_seconds(), 0)

        with patch.dict(
            os.environ,
            {"FLOW2API_UPLOAD_CONCURRENCY": "0", "FLOW2API_UPLOAD_CACHE_TTL_SECONDS": "bad"},
        ):
            self.assertEqual(gh._get_upload_concurrency(), 1)
            self.assertEqual(gh._get_upload_cache_ttl_seconds(), 1800)

    async def test_l1_cache_hit_and_token_project_isolation_and_account_reassignment(self):
        handler = _make_handler(db=self.db)
        counter = 0

        async def upload(*args, **kwargs):
            nonlocal counter
            counter += 1
            return f"mid-{counter}"

        handler.flow_client.upload_image = AsyncMock(side_effect=upload)
        img = b"same-image-bytes"

        t1 = _make_token(1, "proj-a", email="alice@example.com")
        m1, h1 = await handler._upload_image_cached(
            token=t1, project_id="proj-a", image_bytes=img, aspect_ratio="LANDSCAPE"
        )
        m1_hit, h1_hit = await handler._upload_image_cached(
            token=t1, project_id="proj-a", image_bytes=img, aspect_ratio="LANDSCAPE"
        )
        self.assertEqual((m1, h1), ("mid-1", False))
        self.assertEqual((m1_hit, h1_hit), ("mid-1", True))

        # Different project -> cache miss
        m2, h2 = await handler._upload_image_cached(
            token=t1, project_id="proj-b", image_bytes=img, aspect_ratio="LANDSCAPE"
        )
        self.assertEqual((m2, h2), ("mid-2", False))

        # Different token -> cache miss
        t2 = _make_token(2, "proj-a", email="alice@example.com")
        m3, h3 = await handler._upload_image_cached(
            token=t2, project_id="proj-a", image_bytes=img, aspect_ratio="LANDSCAPE"
        )
        self.assertEqual((m3, h3), ("mid-3", False))

        # Reassigned token row (same token_id + project_id, different email) -> isolated!
        t1_reassigned = _make_token(1, "proj-a", email="bob@example.com")
        m4, h4 = await handler._upload_image_cached(
            token=t1_reassigned, project_id="proj-a", image_bytes=img, aspect_ratio="LANDSCAPE"
        )
        self.assertEqual((m4, h4), ("mid-4", False))

    async def test_l2_sqlite_persistence_and_l2_promotion_preserves_expiry(self):
        token = _make_token(5, "proj-l2", email="l2@example.com")
        img = b"l2-persisted-img"
        handler1 = _make_handler(db=self.db)
        handler1.flow_client.upload_image = AsyncMock(return_value="mid-l2-1")

        mid1, hit1 = await handler1._upload_image_cached(
            token=token, project_id="proj-l2", image_bytes=img, aspect_ratio="LANDSCAPE"
        )
        self.assertEqual((mid1, hit1), ("mid-l2-1", False))

        # Clear L1 to simulate restart, confirm L2 hit and expiry preservation
        gh._UPLOADED_IMAGE_CACHE.clear()
        handler2 = _make_handler(db=self.db)
        handler2.flow_client.upload_image = AsyncMock(return_value="mid-l2-new")

        mid2, hit2 = await handler2._upload_image_cached(
            token=token, project_id="proj-l2", image_bytes=img, aspect_ratio="LANDSCAPE"
        )
        self.assertEqual((mid2, hit2), ("mid-l2-1", True))
        handler2.flow_client.upload_image.assert_not_awaited()

        # TTL=0 disables cache completely
        with patch.dict(os.environ, {"FLOW2API_UPLOAD_CACHE_TTL_SECONDS": "0"}):
            mid3, hit3 = await handler2._upload_image_cached(
                token=token, project_id="proj-l2", image_bytes=img, aspect_ratio="LANDSCAPE"
            )
            self.assertEqual((mid3, hit3), ("mid-l2-new", False))

    async def test_singleflight_owner_cancel_and_pre_upload_skip_recover_waiter(self):
        token = _make_token(10, "proj-sf")
        img = b"singleflight-img"
        owner_started = asyncio.Event()
        upload_calls = 0

        async def controlled_upload(*args, **kwargs):
            nonlocal upload_calls
            upload_calls += 1
            if upload_calls == 1:
                owner_started.set()
                await asyncio.Future()
            return f"recovered-{upload_calls}"

        handler = _make_handler(db=self.db)
        handler.flow_client.upload_image = AsyncMock(side_effect=controlled_upload)

        t_owner = asyncio.create_task(
            handler._upload_image_cached(
                token=token, project_id="proj-sf", image_bytes=img, aspect_ratio="LANDSCAPE"
            )
        )
        await asyncio.wait_for(owner_started.wait(), timeout=2.0)

        t_waiter = asyncio.create_task(
            handler._upload_image_cached(
                token=token, project_id="proj-sf", image_bytes=img, aspect_ratio="LANDSCAPE"
            )
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual(len(gh._UPLOADED_IMAGE_INFLIGHT), 1)

        t_owner.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t_owner

        mid_b, hit_b = await asyncio.wait_for(t_waiter, timeout=2.0)
        self.assertEqual((mid_b, hit_b), ("recovered-2", False))
        self.assertEqual(len(gh._UPLOADED_IMAGE_INFLIGHT), 0)

        # Now test owner failing check_quota with pre_upload_skip -> waiter runs its own upload!
        gh._UPLOADED_IMAGE_CACHE.clear()
        img2 = b"singleflight-quota-skip"
        owner_gate = asyncio.Event()
        owner_entered = asyncio.Event()

        async def db_get_slow(*args, **kwargs):
            if not owner_entered.is_set():
                owner_entered.set()
                await owner_gate.wait()
            return None

        handler.db = SimpleNamespace(
            get_uploaded_image_cache=AsyncMock(side_effect=db_get_slow),
            upsert_uploaded_image_cache=AsyncMock(),
        )
        handler.flow_client.upload_image = AsyncMock(return_value="waiter-own-media")

        def owner_quota_fail():
            err = RuntimeError("PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED (pre-upload cooldown skip)")
            err.pre_upload_skip = True
            raise err

        t_quota_owner = asyncio.create_task(
            handler._upload_image_cached(
                token=token,
                project_id="proj-sf",
                image_bytes=img2,
                aspect_ratio="LANDSCAPE",
                check_quota=owner_quota_fail,
            )
        )
        await asyncio.wait_for(owner_entered.wait(), timeout=2.0)
        t_other_model_waiter = asyncio.create_task(
            handler._upload_image_cached(
                token=token,
                project_id="proj-sf",
                image_bytes=img2,
                aspect_ratio="LANDSCAPE",
                check_quota=lambda: None,
            )
        )
        await asyncio.sleep(0)
        owner_gate.set()

        with self.assertRaises(RuntimeError):
            await t_quota_owner
        mid_other, hit_other = await asyncio.wait_for(t_other_model_waiter, timeout=2.0)
        self.assertEqual((mid_other, hit_other), ("waiter-own-media", False))

    async def test_stale_cache_invalidation_one_shot_retry_and_cold_duplicate_guard(self):
        token = _make_token(20, "proj-stale")
        img = b"stale-ref-image"
        handler = _make_handler(db=self.db)
        handler.flow_client.upload_image = AsyncMock(
            side_effect=["stale-mid", "fresh-mid"]
        )
        # Seed cache first
        await handler._upload_image_cached(
            token=token, project_id="proj-stale", image_bytes=img, aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE"
        )

        # Next image generation hits cache, gets MEDIA_NOT_FOUND, invalidates & re-uploads ONCE
        handler.flow_client.generate_image = AsyncMock(
            side_effect=[
                RuntimeError("Flow frontend RPC rejected: media not found"),
                (
                    {
                        "media": [
                            {
                                "name": "gen-ok",
                                "image": {
                                    "generatedImage": {"fifeUrl": "https://example.invalid/ok.png"}
                                },
                            }
                        ]
                    },
                    "sess-ok",
                    {},
                ),
            ]
        )
        perf_trace = {}
        gen_result = handler._create_generation_result()
        chunks = [
            c
            async for c in handler._handle_image_generation(
                token=token,
                project_id="proj-stale",
                model_config={
                    "type": "image",
                    "model_name": "BELUGA",
                    "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE",
                },
                prompt="draw",
                images=[img],
                stream=False,
                perf_trace=perf_trace,
                generation_result=gen_result,
            )
        ]
        self.assertTrue(gen_result["success"])
        self.assertEqual(len(chunks), 1)
        self.assertEqual(handler.flow_client.generate_image.await_count, 2)
        self.assertEqual(perf_trace["image_generation"]["upload_cache_stale_retries"], 1)

        # Cold in-request duplicate images must NOT trigger stale retry (0 cross-request cache hits)
        gh._UPLOADED_IMAGE_CACHE.clear()
        img_cold = b"cold-dup-img"
        handler2 = _make_handler(db=self.db)
        handler2.flow_client.upload_image = AsyncMock(return_value="fresh-dup-mid")
        handler2.flow_client.generate_image = AsyncMock(
            side_effect=RuntimeError("Flow frontend RPC rejected: media not found")
        )
        perf2 = {}
        with self.assertRaises(RuntimeError):
            _ = [
                c
                async for c in handler2._handle_image_generation(
                    token=token,
                    project_id="proj-stale",
                    model_config={
                        "type": "image",
                        "model_name": "BELUGA",
                        "aspect_ratio": "IMAGE_ASPECT_RATIO_LANDSCAPE",
                    },
                    prompt="cold dup",
                    images=[img_cold, img_cold],
                    stream=False,
                    perf_trace=perf2,
                )
            ]
        self.assertEqual(handler2.flow_client.upload_image.await_count, 1)
        self.assertEqual(handler2.flow_client.generate_image.await_count, 1)
        self.assertEqual(perf2["image_generation"]["upload_cache_hits"], 0)
        self.assertEqual(perf2["image_generation"]["upload_in_request_dedup_hits"], 1)
        self.assertNotIn("upload_cache_stale_retries", perf2["image_generation"])

    async def test_video_multi_image_parallel_upload_and_missing_source_video_guard(self):
        token = _make_token(30, "proj-vid")
        imgs = [b"vid-ref-1", b"vid-ref-2", b"vid-ref-3"]
        handler = _make_handler(db=self.db)
        handler.flow_client.upload_image = AsyncMock(
            side_effect=lambda at, data, *a, **kw: f"vid-{data.decode()}"
        )

        # Omni 3 images -> reference_images mode in exact order
        gen_res = handler._create_generation_result()
        chunks = [
            c
            async for c in handler._handle_video_generation(
                token=token,
                project_id="proj-vid",
                model_config={
                    "type": "video",
                    "video_type": "omni",
                    "model_key": "macaron_cookie_t2v_8s",
                    "reference_model_key": "macaron_cookie_r2v_8s",
                    "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
                    "max_images": 10,
                },
                prompt="omni refs",
                images=imgs,
                stream=False,
                generation_result=gen_res,
            )
        ]
        self.assertTrue(gen_res["success"])
        self.assertEqual(len(chunks), 1)
        sent_refs = handler.flow_client.generate_video_reference_images.await_args.kwargs["reference_images"]
        self.assertEqual([r["mediaId"] for r in sent_refs], ["vid-vid-ref-1", "vid-vid-ref-2", "vid-vid-ref-3"])

        # Missing source video during omni video edit must NOT invalidate/re-upload reference images
        handler.flow_client.generate_video_edit = AsyncMock(
            side_effect=RuntimeError("Flow frontend RPC rejected: media not found")
        )
        handler.flow_client.upload_image.reset_mock()
        with self.assertRaises(RuntimeError):
            _ = [
                c
                async for c in handler._handle_video_generation(
                    token=token,
                    project_id="proj-vid",
                    model_config={
                        "type": "video",
                        "video_type": "omni",
                        "model_key": "macaron_cookie_t2v_8s",
                        "edit_model_key": "macaron_cookie_edit",
                        "aspect_ratio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
                        "max_images": 10,
                    },
                    prompt="edit clip",
                    images=[imgs[0]],
                    source_videos=[b"mp4-bytes"],
                    stream=False,
                )
            ]
        handler.flow_client.upload_image.assert_not_awaited()
        handler.flow_client.generate_video_edit.assert_awaited_once()

    async def test_parallel_upload_cookie_cas_serialization_and_type_error_guard(self):
        def snapshot(a, b, include_old=True):
            pairs = [("__Secure-1PSID", a), ("OSID", b)]
            if include_old:
                pairs.append(("OLD", "removed"))
            return json.dumps(
                [
                    dict(name=k, value=v, domain=".google.com", path="/", secure=True)
                    for k, v in pairs
                ]
            )

        cookies_orig = snapshot("orig", "orig")
        cookies_c1 = snapshot("rot-1", "orig", include_old=False)
        cookies_c2 = snapshot("orig", "rot-2")

        conflict = gh._merge_upload_cookie_changes(
            cookies_orig, snapshot("late", "rot-2"), cookies_c1
        )
        self.assertEqual([item["value"] for item in json.loads(conflict)], ["rot-1", "rot-2"])

        token_id = await self.db.add_token(
            Token(
                id=None,
                st="frontend-initial",
                email="cookie-race@example.com",
                google_cookies=cookies_orig,
                current_project_id="proj-cookie",
                at="at-cookie",
            )
        )
        token = await self.db.get_token(token_id)

        both_started = asyncio.Event()
        allow_second = asyncio.Event()
        started_count = 0

        class _RotatingFlowClient(FlowFrontendMixin):
            def __init__(self):
                self._flow_cookie_storage_ctx = contextvars.ContextVar(
                    "flow_cookie_storage", default=None
                )

            async def upload_image(self, at, image_bytes, aspect_ratio, **kwargs):
                nonlocal started_count
                orig = kwargs.get("google_cookies")
                started_count += 1
                if started_count == 2:
                    both_started.set()
                await asyncio.wait_for(both_started.wait(), timeout=2.0)
                if image_bytes == b"c-img-1":
                    self._flow_cookie_storage_ctx.set((orig, cookies_c1))
                    return "mid-c1"
                await asyncio.wait_for(allow_second.wait(), timeout=2.0)
                self._flow_cookie_storage_ctx.set((orig, cookies_c2))
                return "mid-c2"

        flow_client = _RotatingFlowClient()
        handler = _make_handler(db=self.db, flow_client=flow_client)
        orig_fallback = handler._persist_rotated_cookies_fallback
        persist_order = []

        async def tracked_fallback(tok, *, original_cookies, updated_cookies):
            res = await orig_fallback(
                tok, original_cookies=original_cookies, updated_cookies=updated_cookies
            )
            persist_order.append((original_cookies, res))
            if len(persist_order) == 1:
                allow_second.set()
            return res

        handler._persist_rotated_cookies_fallback = tracked_fallback
        media_ids, hits, misses = await handler._upload_images_parallel(
            token=token,
            project_id="proj-cookie",
            images=[b"c-img-1", b"c-img-2"],
            aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
        )
        self.assertEqual(media_ids, ["mid-c1", "mid-c2"])
        self.assertEqual((hits, misses), (0, 2))
        self.assertEqual([base for base, _ in persist_order], [cookies_orig, cookies_c1])
        self.assertEqual(
            [(c["name"], c["value"]) for c in json.loads(token.google_cookies)],
            [("__Secure-1PSID", "rot-1"), ("OSID", "rot-2")],
        )
        self.assertEqual((await self.db.get_token(token_id)).google_cookies, token.google_cookies)
        self.assertIsNone(flow_client._flow_cookie_storage_ctx.get())

        # TypeError from token_manager.persist_rotated_cookies must not retry
        handler2 = _make_handler(db=self.db)
        handler2.flow_client.get_updated_flow_cookies = Mock(return_value="OSID=updated")
        persist_mock = AsyncMock(side_effect=TypeError("persist failed"))
        handler2.token_manager.persist_rotated_cookies = persist_mock
        tok2 = _make_token(99, "proj-99")
        await handler2._persist_rotated_upload_cookies(
            token=tok2, original_cookies=tok2.google_cookies
        )
        persist_mock.assert_awaited_once_with(tok2, original_cookies=tok2.google_cookies)

    async def test_l1_and_l2_eviction_on_token_and_project_deletion(self):
        tok1_id = await self.db.add_token(
            Token(
                id=None,
                st="st-evict-1",
                email="evict1@example.com",
                current_project_id="proj-evict-a",
                at="at-1",
            )
        )
        tok2_id = await self.db.add_token(
            Token(
                id=None,
                st="st-evict-2",
                email="evict2@example.com",
                current_project_id="proj-evict-b",
                at="at-2",
            )
        )
        await self.db.add_project(
            Project(project_id="proj-evict-a", token_id=tok1_id, project_name="A")
        )
        await self.db.add_project(
            Project(project_id="proj-evict-b", token_id=tok2_id, project_name="B")
        )

        t1 = await self.db.get_token(tok1_id)
        t2 = await self.db.get_token(tok2_id)
        handler = _make_handler(db=self.db)
        handler.flow_client.upload_image = AsyncMock(side_effect=["m1", "m2"])
        await handler._upload_image_cached(
            token=t1, project_id="proj-evict-a", image_bytes=b"evict-a", aspect_ratio="LANDSCAPE"
        )
        await handler._upload_image_cached(
            token=t2, project_id="proj-evict-b", image_bytes=b"evict-b", aspect_ratio="LANDSCAPE"
        )
        self.assertEqual(len(gh._UPLOADED_IMAGE_CACHE), 2)

        await self.db.delete_project("proj-evict-a")
        self.assertEqual(len(gh._UPLOADED_IMAGE_CACHE), 1)
        self.assertEqual(next(iter(gh._UPLOADED_IMAGE_CACHE.keys()))[0], tok2_id)

        await self.db.delete_token(tok2_id)
        self.assertEqual(len(gh._UPLOADED_IMAGE_CACHE), 0)


if __name__ == "__main__":
    unittest.main()
