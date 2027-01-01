"""Structured model catalog and runtime DEPRECATED_MODEL_KEY circuit breaker."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .account_tiers import (
    PAYGATE_TIER_ONE,
    get_paygate_tier_rank,
    get_required_paygate_tier_for_model,
    normalize_user_paygate_tier,
)
from .model_resolver import MODEL_SUPPORTED_ASPECTS, MODEL_SUPPORTED_SIZES

DEFAULT_RUNTIME_DEPRECATED_TTL_S = max(
    60,
    int(os.getenv("FLOW2API_RUNTIME_DEPRECATED_TTL_SECONDS", "86400") or "86400"),
)

_RUNTIME_DEPRECATED_LOCK = threading.Lock()
_RUNTIME_DEPRECATED: Dict[str, float] = {}

_SLUG_TO_RATIO: Dict[str, str] = {
    "landscape": "16:9",
    "portrait": "9:16",
    "square": "1:1",
    "four-three": "4:3",
    "three-four": "3:4",
    "three-two": "3:2",
    "two-three": "2:3",
    "five-four": "5:4",
    "four-five": "4:5",
    "ultrawide": "21:9",
    "four-one": "4:1",
    "one-four": "1:4",
    "eight-one": "8:1",
    "one-eight": "1:8",
}

_PREFERRED_RATIO_ORDER: Tuple[str, ...] = (
    "16:9",
    "9:16",
    "1:1",
    "4:3",
    "3:4",
    "3:2",
    "2:3",
    "5:4",
    "4:5",
    "21:9",
    "4:1",
    "1:4",
    "8:1",
    "1:8",
)

_IMAGE_CATALOG_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "model": "nano-banana-3",
        "base": "nano-banana-3",
        "display_name": "Nano Banana 3",
        "aliases": ("Nano Banana 3", "paper-volcano"),
        "modes": ("text_to_image", "image_to_image"),
        "thinking_levels": ("low", "med", "high"),
        "default_thinking_level": "med",
        "max_images": 10,
    },
    {
        "model": "nano-banana-pro",
        "base": "gemini-3.0-pro-image",
        "display_name": "Nano Banana Pro",
        "aliases": ("gemini-3.0-pro-image", "Nano Banana Pro"),
        "modes": ("text_to_image", "image_to_image"),
        "max_images": 10,
    },
    {
        "model": "nano-banana-2",
        "base": "gemini-3.1-flash-image",
        "display_name": "Nano Banana 2.1",
        "aliases": ("nano-banana-2.1", "gemini-3.1-flash-image", "Nano Banana 2.1", "Nano Banana 2"),
        "modes": ("text_to_image", "image_to_image"),
        "max_images": 10,
    },
    {
        "model": "nano-banana-2-lite",
        "base": "gemini-3.1-flash-lite-image",
        "display_name": "Nano Banana 2 Lite",
        "aliases": ("gemini-3.1-flash-lite-image", "Nano Banana 2 Lite"),
        "modes": ("text_to_image", "image_to_image"),
        "max_images": 10,
    },
    {
        "model": "imagen-4.0-generate-preview",
        "base": "imagen-4.0-generate-preview",
        "display_name": "Imagen 4",
        "aliases": ("imagen", "Imagen 4"),
        "modes": ("text_to_image",),
        "max_images": 0,
    },
)


def canonicalize_catalog_model_id(model_name: Optional[str]) -> Optional[str]:
    """Map an internal MODEL_CONFIG key or public alias to its canonical catalog ID."""
    raw = str(model_name or "").strip()
    if not raw:
        return None
    low = raw.lower()
    if low.startswith("models/"):
        low = low[len("models/") :]
    if low.startswith("flow:"):
        low = low[len("flow:") :]

    if (
        low.startswith("nano-banana-3")
        or low.startswith("nanobanana-3")
        or low.startswith("nano-banana3")
        or low.startswith("nanobanana3")
        or low in {"nano banana 3", "nano banana3", "paper-volcano", "paper_volcano", "paper volcano"}
        or (
            low.startswith("gemini-3.1-flash-image-thinking-")
            and not low.startswith("gemini-3.1-flash-image-thinking-minimal")
        )
    ):
        return "nano-banana-3"

    if (
        low.startswith("gemini-3.0-pro-image")
        or low.startswith("nano-banana-pro")
        or low.startswith("nanobanana-pro")
        or low == "nano banana pro"
    ):
        return "nano-banana-pro"

    if (
        low.startswith("gemini-3.1-flash-lite-image")
        or low.startswith("nano-banana-2-lite")
        or low.startswith("nanobanana-2-lite")
        or low.startswith("nano-banana-lite")
        or low in {"nano banana 2 lite", "nano banana lite", "harbor-seal"}
    ):
        return "nano-banana-2-lite"

    if (
        low.startswith("gemini-3.1-flash-image-thinking-minimal")
        or low.startswith("gemini-3.1-flash-image")
        or low.startswith("nano-banana-2.1")
        or low.startswith("nanobanana-2.1")
        or low.startswith("nano-banana-2")
        or low.startswith("nanobanana-2")
        or low.startswith("nano-banana2")
        or low.startswith("nanobanana2")
        or low in {"nano banana 2.1", "nano banana 2", "nano banana2", "beluga"}
    ):
        return "nano-banana-2"

    if low.startswith("imagen-4.0-generate-preview") or low in {"imagen", "imagen 4"}:
        return "imagen-4.0-generate-preview"

    if (
        (
            low.startswith("omni_1_2")
            or low.startswith("omni-1.2")
            or low.startswith("macaron_cookie")
            or low == "omni 1.2 flash"
        )
        and "extend" not in low
    ):
        return "omni-1.2-flash"

    if (
        (
            low.startswith("veo_3_1_")
            or low.startswith("veo-3.1-")
            or low == "veo 3.1 - lite"
        )
        and "lite" in low
        and "extend" not in low
        and "extension" not in low
    ):
        return "veo-3.1-lite-generate-preview"

    return None


def _prune_expired_locked(now: float) -> None:
    expired = [k for k, expires_at in _RUNTIME_DEPRECATED.items() if expires_at <= now]
    for key in expired:
        _RUNTIME_DEPRECATED.pop(key, None)


def mark_runtime_model_deprecated(
    model_name: Optional[str],
    *,
    ttl_seconds: Optional[int] = None,
) -> Optional[str]:
    """Record a model that returned DEPRECATED_MODEL_KEY from upstream Google Flow."""
    canonical = canonicalize_catalog_model_id(model_name)
    if not canonical:
        return None
    ttl = DEFAULT_RUNTIME_DEPRECATED_TTL_S if ttl_seconds is None else max(1, int(ttl_seconds))
    now = time.monotonic()
    with _RUNTIME_DEPRECATED_LOCK:
        _prune_expired_locked(now)
        _RUNTIME_DEPRECATED[canonical] = now + ttl
    return canonical


def is_runtime_model_deprecated(model_name: Optional[str]) -> bool:
    """Return True if the model is currently tripped in the runtime deprecation registry."""
    canonical = canonicalize_catalog_model_id(model_name)
    if not canonical:
        return False
    now = time.monotonic()
    with _RUNTIME_DEPRECATED_LOCK:
        _prune_expired_locked(now)
        expires_at = _RUNTIME_DEPRECATED.get(canonical)
        return expires_at is not None and expires_at > now


def list_runtime_deprecated_models() -> List[str]:
    """Return sorted canonical IDs currently tripped by runtime deprecation."""
    now = time.monotonic()
    with _RUNTIME_DEPRECATED_LOCK:
        _prune_expired_locked(now)
        return sorted(_RUNTIME_DEPRECATED.keys())


def clear_runtime_deprecated_models() -> None:
    """Clear the runtime deprecation registry (intended for tests and recovery)."""
    with _RUNTIME_DEPRECATED_LOCK:
        _RUNTIME_DEPRECATED.clear()


def _ordered_ratios_from_slugs(slugs: List[str]) -> List[str]:
    mapped = {_SLUG_TO_RATIO[s] for s in slugs if s in _SLUG_TO_RATIO}
    return [r for r in _PREFERRED_RATIO_ORDER if r in mapped]


def build_structured_model_catalog(
    *,
    max_paygate_tier: Optional[str] = None,
    active_accounts: int = 0,
) -> Dict[str, Any]:
    """Build the authoritative structured Flow model catalog from MODEL_CONFIG and live tiers."""
    from ..services.generation_handler import MODEL_CONFIG, _is_active_flow_video_model_key

    effective_tier = (
        normalize_user_paygate_tier(max_paygate_tier)
        if max_paygate_tier
        else PAYGATE_TIER_ONE
    )
    effective_rank = get_paygate_tier_rank(effective_tier)

    image_entries: List[Dict[str, Any]] = []
    for spec in _IMAGE_CATALOG_SPECS:
        model_id = spec["model"]
        if is_runtime_model_deprecated(model_id):
            continue
        base = spec["base"]
        supported_slugs = list(MODEL_SUPPORTED_ASPECTS.get(base, []))
        active_slugs = [
            slug
            for slug in supported_slugs
            if (
                (cfg := MODEL_CONFIG.get(f"{base}-{slug}")) is not None
                and cfg.get("type") == "image"
                and not cfg.get("deprecated")
            )
        ]
        if not active_slugs:
            continue

        ratios = _ordered_ratios_from_slugs(active_slugs)
        if not ratios:
            continue

        resolutions: List[str] = ["1K"]
        for raw_sz in MODEL_SUPPORTED_SIZES.get(base, []):
            sz_low = str(raw_sz).strip().lower()
            if not sz_low:
                continue
            has_active_sz = any(
                (cfg := MODEL_CONFIG.get(f"{base}-{slug}-{sz_low}")) is not None
                and cfg.get("type") == "image"
                and not cfg.get("deprecated")
                for slug in active_slugs
            )
            if not has_active_sz:
                continue
            req_tier = get_required_paygate_tier_for_model(f"{base}-{sz_low}")
            if effective_rank >= get_paygate_tier_rank(req_tier):
                up = sz_low.upper()
                if up not in resolutions:
                    resolutions.append(up)

        modes = list(spec["modes"])
        max_images = int(spec.get("max_images", 0))
        ref_limits: Dict[str, Dict[str, int]] = (
            {"image_to_image": {"images": max_images}}
            if "image_to_image" in modes and max_images > 0
            else {}
        )
        defaults: Dict[str, Any] = {
            "mode": modes[0],
            "ratio": "16:9" if "16:9" in ratios else ratios[0],
            "resolution": resolutions[0],
        }
        entry: Dict[str, Any] = {
            "model": model_id,
            "display_name": spec["display_name"],
            "aliases": list(spec.get("aliases", ())),
            "kind": "image",
            "modes": modes,
            "ratios": ratios,
            "resolutions": resolutions,
            "sync": True,
            "ref_limits": ref_limits,
            "defaults": defaults,
        }
        thinking_levels = spec.get("thinking_levels")
        if thinking_levels:
            entry["thinking_levels"] = list(thinking_levels)
            defaults["thinking_level"] = spec.get("default_thinking_level", thinking_levels[0])
        image_entries.append(entry)

    video_entries: List[Dict[str, Any]] = []

    # 1. Omni 1.2 Flash (active non-extend macaron_cookie_* entries)
    omni_base = MODEL_CONFIG.get("omni_1_2") or MODEL_CONFIG.get("omni_1_2_8s")
    if (
        omni_base
        and not omni_base.get("deprecated")
        and not omni_base.get("requires_video_id")
        and _is_active_flow_video_model_key(str(omni_base.get("model_key") or ""))
        and not is_runtime_model_deprecated("omni-1.2-flash")
    ):
        omni_durations: List[int] = []
        omni_resolutions_set = set()
        for dur in range(3, 16):
            cfg_720 = MODEL_CONFIG.get(f"omni_1_2_{dur}s")
            cfg_360 = MODEL_CONFIG.get(f"omni_1_2_360p_{dur}s")
            if cfg_720 and not cfg_720.get("deprecated") and _is_active_flow_video_model_key(str(cfg_720.get("model_key") or "")):
                req_tier = get_required_paygate_tier_for_model(f"omni_1_2_{dur}s")
                if effective_rank >= get_paygate_tier_rank(req_tier):
                    omni_durations.append(dur)
                    omni_resolutions_set.add(str(cfg_720.get("resolution") or "720p").lower())
            if cfg_360 and not cfg_360.get("deprecated") and _is_active_flow_video_model_key(str(cfg_360.get("model_key") or "")):
                req_tier = get_required_paygate_tier_for_model(f"omni_1_2_360p_{dur}s")
                if effective_rank >= get_paygate_tier_rank(req_tier):
                    omni_resolutions_set.add(str(cfg_360.get("resolution") or "360p").lower())
        omni_resolutions = [r for r in ("720p", "360p") if r in omni_resolutions_set] or ["720p"]
        max_omni_refs = int(omni_base.get("max_images") or 10)
        if omni_durations:
            video_entries.append(
                {
                    "model": "omni-1.2-flash",
                    "display_name": "Omni 1.2 Flash",
                    "aliases": ["Omni 1.2 Flash", "omni_1_2"],
                    "kind": "video",
                    "modes": ["text_to_video", "first_frame", "first_last_frame", "reference_image"],
                    "ratios": ["16:9", "9:16"],
                    "durations": omni_durations,
                    "resolutions": omni_resolutions,
                    "sync": False,
                    "ref_limits": {
                        "first_frame": {"images": 1},
                        "first_last_frame": {"images": 2},
                        "reference_image": {"images": max_omni_refs},
                    },
                    "defaults": {
                        "mode": "text_to_video",
                        "ratio": "16:9",
                        "duration": 8 if 8 in omni_durations else omni_durations[0],
                        "resolution": omni_resolutions[0],
                    },
                }
            )

    # 2. Veo 3.1 Lite (active non-extend veo_3_1_*_lite* entries)
    veo_lite_base = MODEL_CONFIG.get("veo_3_1_t2v_lite_landscape")
    if (
        veo_lite_base
        and not veo_lite_base.get("deprecated")
        and not veo_lite_base.get("requires_video_id")
        and _is_active_flow_video_model_key(str(veo_lite_base.get("model_key") or ""))
        and not is_runtime_model_deprecated("veo-3.1-lite-generate-preview")
    ):
        video_entries.append(
            {
                "model": "veo-3.1-lite-generate-preview",
                "display_name": "Veo 3.1 Lite",
                "aliases": ["veo-3.1-lite", "Veo 3.1 - Lite"],
                "kind": "video",
                "modes": ["text_to_video", "first_frame", "first_last_frame"],
                "ratios": ["16:9", "9:16"],
                "durations": [4, 6, 8],
                "resolutions": ["720p"],
                "sync": False,
                "ref_limits": {
                    "first_frame": {"images": 1},
                    "first_last_frame": {"images": 2},
                },
                "defaults": {
                    "mode": "text_to_video",
                    "ratio": "16:9",
                    "duration": 4,
                    "resolution": "720p",
                },
            }
        )

    return {
        "meta": {
            "catalog_kind": "upstream_live",
            "verified_online": True,
            "upstream_kind": "zahy",
            "max_paygate_tier": effective_tier,
            "active_accounts": max(0, int(active_accounts)),
            "runtime_deprecated": list_runtime_deprecated_models(),
        },
        "image": image_entries,
        "video": video_entries,
    }
