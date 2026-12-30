import asyncio
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.core.config import config
from src.services.load_balancer import (
    PER_MODEL_QUOTA_COOLDOWN_SECONDS,
    QUOTA_COOLDOWN_SECONDS,
    QUOTA_PROBE_INTERVAL_SECONDS,
    RISK_COOLDOWN_MAX_SECONDS,
    RISK_COOLDOWN_SECONDS,
    LoadBalancer,
)


def _make_token(
    token_id: int,
    *,
    credits: int = 1000,
    tier: str = "PAYGATE_TIER_TWO",
    google_cookies: str | None = "__Secure-OSID=valid-osid-cookie",
    last_st_refresh_result: str | None = "success",
    image_enabled: bool = True,
    video_enabled: bool = True,
):
    return SimpleNamespace(
        id=token_id,
        email=f"user{token_id}@example.com",
        at=f"at-{token_id}",
        google_cookies=google_cookies,
        last_st_refresh_result=last_st_refresh_result,
        user_paygate_tier=tier,
        image_enabled=image_enabled,
        video_enabled=video_enabled,
        credits=credits,
        image_concurrency=-1,
        video_concurrency=-1,
    )


def _make_load_balancer(tokens, *, auto_upscale: bool = True, concurrency_manager=None):
    token_manager = MagicMock()
    token_manager.get_active_tokens = AsyncMock(return_value=tokens)
    token_manager.ensure_valid_token = AsyncMock(side_effect=lambda t: t)
    token_manager.needs_at_refresh = MagicMock(return_value=False)
    token_manager.db = SimpleNamespace(
        get_generation_config=AsyncMock(
            return_value=SimpleNamespace(auto_upscale_enabled=auto_upscale)
        )
    )

    lb = LoadBalancer(token_manager, concurrency_manager=concurrency_manager)
    lb._check_extension_route = AsyncMock(return_value=(True, ""))
    return lb, token_manager


class PerModelBucketNormalizationAndIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cooldown_isolates_by_model_and_media_bucket(self):
        lb, _ = _make_load_balancer([_make_token(1), _make_token(2)])

        duration = lb.mark_token_quota_exhausted(1, "image", model="nano-banana-3")
        self.assertEqual(duration, PER_MODEL_QUOTA_COOLDOWN_SECONDS)

        # Same model family variants share the same bucket
        self.assertTrue(lb.is_token_quota_exhausted(1, "image", model="nano-banana-3"))
        self.assertTrue(
            lb.is_token_quota_exhausted(
                1, "image", model="gemini-3.1-flash-image-thinking-low-portrait"
            )
        )
        self.assertTrue(
            lb.is_token_quota_exhausted(1, "image", model="beluga_thinking_2k")
        )

        # Different image model buckets on the same token are NOT blocked
        self.assertFalse(
            lb.is_token_quota_exhausted(
                1, "image", model="gemini-3.0-pro-image-landscape"
            )
        )
        self.assertFalse(
            lb.is_token_quota_exhausted(
                1, "image", model="gemini-3.1-flash-image-landscape"
            )
        )
        self.assertFalse(
            lb.is_token_quota_exhausted(
                1, "image", model="gemini-3.1-flash-lite-image-square"
            )
        )

        # Video scope on the same token is NOT blocked
        self.assertFalse(
            lb.is_token_quota_exhausted(
                1, "video", model="veo-3.1-lite-i2v-6s-landscape"
            )
        )

        # Token 2 is unaffected
        self.assertFalse(lb.is_token_quota_exhausted(2, "image", model="nano-banana-3"))

        # select_token skips token 1 for nano-banana-3 when skip_quota_exhausted=True
        picked_same = await lb.select_token(
            for_image_generation=True,
            model="gemini-3.1-flash-image-thinking-high-square",
            exclude_token_ids={2},
            skip_quota_exhausted=True,
            allow_quota_probe=False,
        )
        self.assertIsNone(picked_same)

        # select_token fails over to token 2 automatically
        picked_failover = await lb.select_token(
            for_image_generation=True,
            model="nano-banana-3",
            skip_quota_exhausted=True,
            allow_quota_probe=False,
        )
        self.assertIsNotNone(picked_failover)
        self.assertEqual(picked_failover.id, 2)

        # select_token still picks token 1 for another image model
        picked_other = await lb.select_token(
            for_image_generation=True,
            model="gemini-3.0-pro-image-landscape",
            exclude_token_ids={2},
            skip_quota_exhausted=True,
            allow_quota_probe=False,
        )
        self.assertIsNotNone(picked_other)
        self.assertEqual(picked_other.id, 1)

        # select_token still picks token 1 for video models
        picked_video = await lb.select_token(
            for_video_generation=True,
            model="veo-3.1-lite-i2v-6s-landscape",
            exclude_token_ids={2},
            skip_quota_exhausted=True,
            allow_quota_probe=False,
        )
        self.assertIsNotNone(picked_video)
        self.assertEqual(picked_video.id, 1)

    async def test_veo_tiers_and_operations_do_not_over_collapse(self):
        lb, _ = _make_load_balancer([_make_token(1)])

        # Exhaust veo-3.1-quality -> must NOT block fast, lite, ultra, or extend/r2v
        lb.mark_token_quota_exhausted(
            1, "video", model="veo-3.1-quality-8s-landscape"
        )
        self.assertTrue(
            lb.is_token_quota_exhausted(
                1, "video", model="veo-3.1-quality-8s-portrait"
            )
        )
        self.assertTrue(
            lb.is_token_quota_exhausted(1, "video", model="veo_3_1_t2v_portrait")
        )
        for unaffected in (
            "veo-3.1-fast",
            "veo-3.1-fast-8s-landscape",
            "veo-3.1-lite",
            "veo-3.1-lite-i2v-6s-landscape",
            "veo_3_1_t2v_fast_ultra",
            "veo-3.1-quality-extend-8s-landscape",
            "veo-3.1-fast-r2v-8s-landscape",
        ):
            with self.subTest(unaffected=unaffected):
                self.assertFalse(
                    lb.is_token_quota_exhausted(1, "video", model=unaffected)
                )

        # Exhaust veo-3.1-fast-landscape -> groups landscape/portrait/4s/8s/resolution variants
        lb.clear_token_quota_exhausted(1)
        lb.mark_token_quota_exhausted(1, "video", model="veo-3.1-fast-landscape")
        for same_fast_bucket in (
            "veo-3.1-fast-portrait",
            "veo-3.1-fast-4s-landscape",
            "veo-3.1-fast-8s-portrait",
            "veo_3_1_t2v_fast_landscape",
            "veo_3_1_t2v_fast_4k",
        ):
            with self.subTest(same_fast_bucket=same_fast_bucket):
                self.assertTrue(
                    lb.is_token_quota_exhausted(1, "video", model=same_fast_bucket)
                )
        for other_veo_bucket in (
            "veo-3.1-quality-8s-landscape",
            "veo-3.1-lite-8s-landscape",
            "veo_3_1_t2v_fast_ultra",
            "veo-3.1-fast-r2v-8s-landscape",
            "veo-3.1-fast-extend-8s-landscape",
        ):
            with self.subTest(other_veo_bucket=other_veo_bucket):
                self.assertFalse(
                    lb.is_token_quota_exhausted(1, "video", model=other_veo_bucket)
                )

    async def test_omni_1_2_and_omni_1_1_and_extend_are_separated(self):
        lb, _ = _make_load_balancer([_make_token(1)])

        lb.mark_token_quota_exhausted(
            1, "video", model="omni-1.2-flash-8s-landscape"
        )
        for same_omni_1_2 in (
            "omni-1.2-flash",
            "omni-1.2-flash-10s-portrait-360p",
            "omni",
            "omni_portrait",
            "macaron_cookie_t2v_8s",
        ):
            with self.subTest(same_omni_1_2=same_omni_1_2):
                self.assertTrue(
                    lb.is_token_quota_exhausted(1, "video", model=same_omni_1_2)
                )

        # omni-1.1 (abra*) and omni-1.2 extend must NOT be blocked
        for unaffected in (
            "omni-1.1-flash",
            "omni-1.1-flash-8s-landscape",
            "abra_t2v_8s",
            "omni-1.2-flash-extend-8s-landscape",
            "macaron_cookie_extend_8s",
        ):
            with self.subTest(unaffected=unaffected):
                self.assertFalse(
                    lb.is_token_quota_exhausted(1, "video", model=unaffected)
                )

    async def test_cooldown_expires_automatically_after_ttl(self):
        lb, _ = _make_load_balancer([_make_token(1)])
        lb.mark_token_quota_exhausted(1, "image", model="nano-banana-3", seconds=60)
        self.assertTrue(lb.is_token_quota_exhausted(1, "image", model="nano-banana-3"))

        key = (1, "image:nano-banana-3")
        lb._quota_cooldown[key] = time.monotonic() - 1.0

        self.assertFalse(lb.is_token_quota_exhausted(1, "image", model="nano-banana-3"))
        picked = await lb.select_token(
            for_image_generation=True,
            model="nano-banana-3",
            skip_quota_exhausted=True,
            allow_quota_probe=False,
        )
        self.assertIsNotNone(picked)
        self.assertEqual(picked.id, 1)

    async def test_select_token_backward_compatible_defaults_and_clear_variants(self):
        lb, _ = _make_load_balancer([_make_token(1), _make_token(2)])
        self.assertEqual(lb.mark_quota_cooldown(1, "image"), QUOTA_COOLDOWN_SECONDS)
        lb.mark_token_quota_exhausted(2, "image", model="nano-banana-3")

        # Default skip_quota_exhausted=False keeps cooled tokens as fallback candidates
        picked = await lb.select_token(for_image_generation=True, model="nano-banana-3")
        self.assertIsNotNone(picked)
        self.assertIn(picked.id, {1, 2})

        # Clear specific model bucket leaves other model buckets intact
        lb.mark_token_quota_exhausted(2, "image", model="nano-banana-pro")
        self.assertTrue(
            lb.clear_quota_cooldown(2, scope="image", model="nano-banana-3")
        )
        self.assertFalse(lb.is_token_quota_exhausted(2, "image", model="nano-banana-3"))
        self.assertTrue(
            lb.is_token_quota_exhausted(2, "image", model="nano-banana-pro")
        )

        # Risk cooldown escalates and never shortens a longer quota cooldown
        s1 = lb.mark_risk_cooldown(1, "image")
        s2 = lb.mark_risk_cooldown(1, "image")
        s3 = lb.mark_risk_cooldown(1, "image")
        s4 = lb.mark_risk_cooldown(1, "image")
        self.assertEqual(s1, RISK_COOLDOWN_SECONDS)
        self.assertEqual(s2, RISK_COOLDOWN_SECONDS * 3)
        self.assertEqual(s3, RISK_COOLDOWN_SECONDS * 9)
        self.assertEqual(s4, RISK_COOLDOWN_MAX_SECONDS)
        self.assertGreater(lb._quota_cooldown[(1, "image")], time.monotonic() + 3600)


class ProbeLeaseOwnershipAndConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    def _due_probe(self, lb: LoadBalancer, token_id: int = 1, model: str | None = "nano-banana-3"):
        key = lb._quota_scope_key(token_id, "image", model)
        lb.mark_token_quota_exhausted(token_id, "image", model=model)
        lb._quota_last_probe[key] -= QUOTA_PROBE_INTERVAL_SECONDS + 5
        return key

    async def test_probe_interval_lease_isolation_and_release(self):
        lb, _ = _make_load_balancer([_make_token(1), _make_token(2)])
        lb.mark_token_quota_exhausted(1, "image", model="nano-banana-3")
        lb.mark_token_quota_exhausted(2, "image", model="nano-banana-3")

        # Not due yet -> returns None even with allow_quota_probe=True
        self.assertIsNone(
            await lb.select_token(
                for_image_generation=True,
                model="nano-banana-3",
                skip_quota_exhausted=True,
                allow_quota_probe=True,
            )
        )

        # Make token 2 older than token 1 -> probes token 2 first
        lb._quota_last_probe[(1, "image:nano-banana-3")] -= QUOTA_PROBE_INTERVAL_SECONDS + 5
        lb._quota_last_probe[(2, "image:nano-banana-3")] -= QUOTA_PROBE_INTERVAL_SECONDS + 20

        lease_a = {}
        picked = await lb.select_token(
            for_image_generation=True,
            model="nano-banana-3",
            skip_quota_exhausted=True,
            allow_quota_probe=True,
            probe_lease_out=lease_a,
        )
        self.assertIsNotNone(picked)
        self.assertEqual(picked.id, 2)
        self.assertEqual(lease_a["qkey"], (2, "image:nano-banana-3"))
        self.assertEqual(lease_a["qkeys"], [(2, "image:nano-banana-3")])
        self.assertTrue(bool(lease_a["lease_token"]))

        # Active lease prevents duplicate probe on token 2 (picks due token 1 instead)
        lease_b = {}
        picked2 = await lb.select_token(
            for_image_generation=True,
            model="nano-banana-3",
            skip_quota_exhausted=True,
            allow_quota_probe=True,
            probe_lease_out=lease_b,
        )
        self.assertIsNotNone(picked2)
        self.assertEqual(picked2.id, 1)
        self.assertNotEqual(lease_a["lease_token"], lease_b["lease_token"])

        # Mismatched lease token cannot release lease_a
        lb.release_quota_probe(
            2, "image", model="nano-banana-3", lease_token="wrong-owner"
        )
        self.assertTrue(
            lb.is_quota_probe_active(
                2, "image", model="nano-banana-3", lease_token=lease_a["lease_token"]
            )
        )
        # get_token_quota_exhausted_keys excludes bucket owned by lease_a, but reports it to others
        self.assertEqual(
            lb.get_token_quota_exhausted_keys(
                2, "image", model="nano-banana-3", lease_token=lease_a["lease_token"]
            ),
            [],
        )
        self.assertEqual(
            lb.get_token_quota_exhausted_keys(
                2, "image", model="nano-banana-3", lease_token="wrong-owner"
            ),
            [(2, "image:nano-banana-3")],
        )

        # Matching lease token releases cleanly
        lb.release_quota_probe(
            2,
            "image",
            model="nano-banana-3",
            lease_token=lease_a["lease_token"],
        )
        self.assertFalse(lb.is_quota_probe_active(2, "image", model="nano-banana-3"))

    async def test_new_quota_during_validation_blocks_selection_and_extend_redirect(self):
        for video in (False, True):
            with self.subTest(video=video):
                tokens = [_make_token(1), _make_token(2)] if video else [_make_token(1)]
                lb, manager = _make_load_balancer(tokens)
                model = "omni-1.2-flash-extend" if video else "nano-banana-3"
                scope = "video" if video else "image"

                async def validate(token):
                    lb.mark_token_quota_exhausted(1, scope, model=model, credits=0)
                    return token

                manager.ensure_valid_token.side_effect = validate
                picked = await lb.select_token(
                    for_image_generation=not video,
                    for_video_generation=video,
                    preferred_token_id=1 if video else None,
                    model=model,
                    track_pending=True,
                    skip_quota_exhausted=True,
                )
                self.assertIsNone(picked)
                manager.ensure_valid_token.assert_awaited_once_with(tokens[0])
                self.assertFalse(lb._image_pending or lb._video_pending)
                self.assertTrue(lb.is_token_quota_exhausted(1, scope, model=model))

    async def test_new_account_limit_or_replaced_probe_during_validation(self):
        for replace in (False, True):
            with self.subTest(replace=replace):
                lb, manager = _make_load_balancer([_make_token(1)])
                key = self._due_probe(lb)
                other = ("other", time.monotonic() + 60)

                async def validate(token):
                    if replace:
                        lb.mark_token_quota_exhausted(1, "image", model="nano-banana-3")
                        lb._quota_probe_inflight[key] = other
                    else:
                        lb.mark_token_quota_exhausted(1, "image")
                    return token

                manager.ensure_valid_token.side_effect = validate
                lease = {}
                picked = await lb.select_token(
                    for_image_generation=True,
                    model="nano-banana-3",
                    track_pending=True,
                    skip_quota_exhausted=True,
                    allow_quota_probe=True,
                    probe_lease_out=lease,
                )
                self.assertIsNone(picked)
                self.assertEqual(lease, {})
                self.assertEqual(lb._image_pending, {})
                self.assertEqual(
                    lb._quota_probe_inflight, {key: other} if replace else {}
                )

    async def test_later_probe_candidate_must_still_be_due(self):
        tokens = [_make_token(1), _make_token(2)]
        lb, manager = _make_load_balancer(tokens)
        model = "nano-banana-3"
        first = self._due_probe(lb)
        lb.mark_token_quota_exhausted(2, "image", model=model)
        lb._quota_last_probe[(2, first[1])] = lb._quota_last_probe[first]

        async def validate(token):
            lb.mark_token_quota_exhausted(2, "image", model=model)
            return None if token.id == 1 else token

        manager.ensure_valid_token.side_effect = validate
        picked = await lb.select_token(
            for_image_generation=True,
            model=model,
            skip_quota_exhausted=True,
            allow_quota_probe=True,
        )
        self.assertIsNone(picked)
        manager.ensure_valid_token.assert_awaited_once_with(tokens[0])
        self.assertEqual(lb._quota_probe_inflight, {})

    async def test_stale_balance_during_load_and_fresh_top_up(self):
        lb, manager = _make_load_balancer([_make_token(1)])
        model = "nano-banana-3"

        async def load(*args, **kwargs):
            lb.mark_token_quota_exhausted(1, "image", model=model, credits=0)
            return 0, None

        with patch.object(lb, "_get_token_load", side_effect=load):
            picked = await lb.select_token(
                for_image_generation=True, model=model, skip_quota_exhausted=True
            )
        self.assertIsNone(picked)
        self.assertTrue(lb.is_token_quota_exhausted(1, "image", model=model))
        manager.get_active_tokens.assert_awaited_once()

        manager.get_active_tokens.return_value = [_make_token(1, credits=50)]
        with patch("src.services.load_balancer.time") as clock:
            clock.monotonic.return_value = time.monotonic() + 1
            picked = await lb.select_token(
                for_image_generation=True, model=model, skip_quota_exhausted=True
            )
        self.assertIsNotNone(picked)
        self.assertEqual(picked.id, 1)
        self.assertFalse(lb.is_token_quota_exhausted(1, "image", model=model))

    async def test_reason_preserves_quota_marked_during_active_token_read(self):
        lb, manager = _make_load_balancer([])

        async def read():
            lb.mark_token_quota_exhausted(1, "image", credits=0)
            return [_make_token(1)]

        manager.get_active_tokens.side_effect = read
        reason = await lb.get_unavailable_reason(for_image_generation=True)
        self.assertIn("配额", reason or "")
        self.assertTrue(lb.is_token_quota_exhausted(1, "image"))

        model_reason = await lb.get_unavailable_reason(
            for_image_generation=True, model="nano-banana-3"
        )
        self.assertIn("nano-banana-3", model_reason or "")
        self.assertIn("每日限额", model_reason or "")

    def test_old_credit_refresh_cannot_overwrite_a_newer_limit_or_recreate_cleared(self):
        lb, _ = _make_load_balancer([_make_token(1)])
        with patch("src.services.load_balancer.time") as clock:
            clock.monotonic.return_value = 100
            lb.mark_quota_cooldown(1, "video")
            clock.monotonic.return_value = 110
            lb.mark_quota_cooldown(1, "video", credits=50)
            # Stale refresh started at 100 must NOT overwrite the newer limit at 110
            lb.update_quota_credit_baseline(1, "video", credits=0, refresh_started=100)
            self.assertTrue(lb.is_token_quota_exhausted(1, "video", credits=50))
            self.assertFalse(lb.is_token_quota_exhausted(1, "video", credits=51))

            # Cleared limit must NOT be recreated by update_quota_credit_baseline
            lb.update_quota_credit_baseline(1, "video", credits=0, refresh_started=200)
            self.assertFalse(lb.is_token_quota_exhausted(1, "video"))

    async def test_limit_during_reservation_releases_slot_pending_and_probe(self):
        lb, _ = _make_load_balancer([_make_token(1)])
        self._due_probe(lb)
        lb.concurrency_manager = AsyncMock()
        lb.concurrency_manager.can_use_image.return_value = True
        lb.concurrency_manager.get_image_inflight.return_value = 0
        lb.concurrency_manager.get_image_remaining.return_value = 1

        async def reserve(token_id):
            lb.mark_token_quota_exhausted(token_id, "image")
            return True

        lb.concurrency_manager.acquire_image.side_effect = reserve
        picked = await lb.select_token(
            for_image_generation=True,
            model="nano-banana-3",
            reserve=True,
            track_pending=True,
            skip_quota_exhausted=True,
            allow_quota_probe=True,
        )
        self.assertIsNone(picked)
        lb.concurrency_manager.release_image.assert_awaited_once_with(1)
        self.assertEqual(lb._image_pending, {})
        self.assertEqual(lb._quota_probe_inflight, {})

    async def test_success_only_clears_still_owned_bucket_and_long_video_recovery(self):
        lb, _ = _make_load_balancer([_make_token(1)])
        model = "nano-banana-3"
        model_key = self._due_probe(lb)
        account_key = self._due_probe(lb, model=None)
        lease = {}
        await lb.select_token(
            for_image_generation=True,
            model=model,
            skip_quota_exhausted=True,
            allow_quota_probe=True,
            probe_lease_out=lease,
        )
        # Re-marking account-wide cooldown removes lease ownership on account_key
        lb.mark_quota_cooldown(1, "image")
        lb.mark_risk_cooldown(1, "image")
        lb.clear_cooldown_after_success(
            1, "image", model=model, lease_token=lease["lease_token"]
        )
        self.assertEqual(lb._quota_exhausted, {account_key})
        self.assertNotIn(model_key, lb._quota_cooldown)
        self.assertNotIn((1, "image"), lb._risk_streak)
        self.assertFalse(lb._quota_probe_inflight)

        # Long video finishing after admission lease timestamp expired still clears if owner unchanged
        vmodel = "omni-1.2-flash"
        vkey = lb._quota_scope_key(1, "video", vmodel)
        lb.mark_token_quota_exhausted(1, "video", model=vmodel)
        lb._quota_last_probe[vkey] -= QUOTA_PROBE_INTERVAL_SECONDS + 5
        vlease = {}
        await lb.select_token(
            for_video_generation=True,
            model=vmodel,
            skip_quota_exhausted=True,
            allow_quota_probe=True,
            probe_lease_out=vlease,
        )
        owner = vlease["lease_token"]
        lb._quota_probe_inflight[vkey] = (owner, time.monotonic() - 1)
        self.assertFalse(lb.is_quota_probe_active(1, "video", model=vmodel))
        lb.clear_cooldown_after_success(1, "video", model=vmodel, lease_token=owner)
        self.assertFalse(lb.is_token_quota_exhausted(1, "video", model=vmodel))

    async def test_cleared_cooldown_during_select_await_does_not_resurrect_last_probe(self):
        lb, token_manager = _make_load_balancer([_make_token(1)])
        qkey = self._due_probe(lb)

        async def clear_during_validation(token):
            lb.clear_token_quota_exhausted(1, "image", model="nano-banana-3")
            return token

        token_manager.ensure_valid_token = AsyncMock(side_effect=clear_during_validation)
        lease_out = {}
        picked = await lb.select_token(
            for_image_generation=True,
            model="nano-banana-3",
            skip_quota_exhausted=True,
            allow_quota_probe=True,
            probe_lease_out=lease_out,
        )
        self.assertIsNotNone(picked)
        self.assertEqual(picked.id, 1)
        self.assertNotIn(qkey, lb._quota_last_probe)
        self.assertNotIn(qkey, lb._quota_probe_inflight)
        self.assertEqual(lease_out, {})

    async def test_cancel_during_validation_releases_probe_lease(self):
        lb, token_manager = _make_load_balancer([_make_token(1)])
        self._due_probe(lb)
        token_manager.ensure_valid_token = AsyncMock(side_effect=asyncio.CancelledError)
        with self.assertRaises(asyncio.CancelledError):
            await lb.select_token(
                for_image_generation=True,
                model="nano-banana-3",
                skip_quota_exhausted=True,
                allow_quota_probe=True,
            )
        self.assertEqual(lb._quota_probe_inflight, {})

    async def test_preferred_exhausted_never_redirects_and_required_token_filters(self):
        lb, _ = _make_load_balancer([_make_token(1), _make_token(2)])
        lb.mark_token_quota_exhausted(1, "video", model="omni-1.2-flash-extend")

        # preferred_token_id=1 is exhausted -> must NOT redirect to token 2
        picked = await lb.select_token(
            for_video_generation=True,
            model="omni-1.2-flash-extend",
            preferred_token_id=1,
            skip_quota_exhausted=True,
            allow_quota_probe=True,
        )
        self.assertIsNone(picked)

        # required_token_id restricts candidate pool strictly
        req_picked = await lb.select_token(
            for_video_generation=True,
            model="omni-1.2-flash",
            required_token_id=2,
        )
        self.assertIsNotNone(req_picked)
        self.assertEqual(req_picked.id, 2)


class LocalCustomizationPreservationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cookie_osid_and_refresh_failure_filters_preserved(self):
        bad_no_cookie = _make_token(1, google_cookies=None)
        bad_no_osid = _make_token(2, google_cookies="SID=abc; HSID=def")
        bad_failed_refresh = _make_token(3, last_st_refresh_result="refresh failed: 401")
        exempt_re_error = _make_token(
            4, last_st_refresh_result="refresh fail: cannot access local variable 're'"
        )
        lb, _ = _make_load_balancer(
            [bad_no_cookie, bad_no_osid, bad_failed_refresh, exempt_re_error]
        )

        picked = await lb.select_token(for_image_generation=True, model="nano-banana-3")
        self.assertIsNotNone(picked)
        self.assertEqual(picked.id, 4)

    async def test_tier_rank_priority_preserved_in_default_and_polling_modes(self):
        free_tok = _make_token(1, tier="PAYGATE_TIER_NOT_PAID")
        pro_tok = _make_token(2, tier="PAYGATE_TIER_ONE")
        ultra_tok = _make_token(3, tier="PAYGATE_TIER_TWO")
        lb, _ = _make_load_balancer([free_tok, pro_tok, ultra_tok])

        old_mode = config.call_logic_mode
        try:
            config.set_call_logic_mode("default")
            picked_default = await lb.select_token(
                for_image_generation=True, model="gemini-2.5-flash-image-landscape"
            )
            self.assertEqual(picked_default.id, 3)

            # Once Ultra is cooled, Pro is preferred over Free
            lb.mark_token_quota_exhausted(
                3, "image", model="gemini-2.5-flash-image-landscape"
            )
            picked_pro = await lb.select_token(
                for_image_generation=True,
                model="gemini-2.5-flash-image-landscape",
                skip_quota_exhausted=True,
            )
            self.assertEqual(picked_pro.id, 2)

            config.set_call_logic_mode("polling")
            picked_poll = await lb.select_token(
                for_image_generation=True,
                model="gemini-2.5-flash-image-landscape",
                skip_quota_exhausted=True,
            )
            self.assertEqual(picked_poll.id, 2)
        finally:
            config.set_call_logic_mode(old_mode)

    async def test_pending_tracking_without_concurrency_manager_and_auto_upscale(self):
        free_tok_1 = _make_token(1, tier="PAYGATE_TIER_NOT_PAID")
        free_tok_2 = _make_token(2, tier="PAYGATE_TIER_NOT_PAID")
        lb, _ = _make_load_balancer([free_tok_1, free_tok_2], auto_upscale=True)

        # With auto_upscale=True, free tier is still eligible for 4k image models
        picked1 = await lb.select_token(
            for_image_generation=True,
            model="gemini-3.0-pro-image-landscape-4k",
            track_pending=True,
        )
        self.assertIsNotNone(picked1)
        # Pending load spreads burst to the other token even without concurrency_manager
        picked2 = await lb.select_token(
            for_image_generation=True,
            model="gemini-3.0-pro-image-landscape-4k",
            track_pending=True,
        )
        self.assertIsNotNone(picked2)
        self.assertNotEqual(picked1.id, picked2.id)

        await lb.release_pending(picked1.id, for_image_generation=True)
        await lb.release_pending(picked2.id, for_image_generation=True)
        self.assertEqual(lb._image_pending, {})

        # With auto_upscale=False, free tier is filtered out for Ultra-only 4k image models
        lb_strict, _ = _make_load_balancer([free_tok_1], auto_upscale=False)
        self.assertIsNone(
            await lb_strict.select_token(
                for_image_generation=True, model="gemini-3.0-pro-image-landscape-4k"
            )
        )
        reason = await lb_strict.get_unavailable_reason(
            for_image_generation=True, model="gemini-3.0-pro-image-landscape-4k"
        )
        self.assertIn("需要", reason or "")


if __name__ == "__main__":
    unittest.main()
