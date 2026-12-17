"""Standalone zero-intrusion FastAPI routes for Flow editor RPC tools.

Endpoints:
- POST /v1/flow/images/segments         (CsdYNb object segmentation)
- POST /v1/flow/images/decompose-layers (b7qELb decompose image into layers)
- POST /v1/flow/images/svg              (NY6MHc generate layered SVG)
- GET  /v1/flow/images/svg/{media_id}   (IeYTke retrieve existing SVG)
- POST /v1/flow/images/upsample         (SPrCad 2K/4K or LcEY2c 8K upsample)
"""

import base64
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from ..core.auth import verify_api_key_flexible
from ..core.model_resolver import ASPECT_RATIO_MAP
from . import routes as main_routes

router = APIRouter()


class FlowMediaToolRequest(BaseModel):
    mediaId: Optional[str] = None
    image: Optional[str] = None
    prompt: Optional[str] = None
    aspectRatio: Optional[str] = None


class FlowSvgGenerateRequest(BaseModel):
    prompt: str
    mediaId: Optional[str] = None
    image: Optional[str] = None
    aspectRatio: Optional[str] = None
    referenceMediaIds: Optional[List[str]] = None


class FlowUpsampleRequest(BaseModel):
    mediaId: Optional[str] = None
    image: Optional[str] = None
    resolution: str = "2k"
    aspectRatio: Optional[str] = None


async def _load_flow_tool_image_bytes(image_str: str) -> bytes:
    cleaned = str(image_str or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Image payload cannot be empty")
    if (
        cleaned.startswith("data:")
        or cleaned.startswith("http://")
        or cleaned.startswith("https://")
        or "/tmp/" in cleaned
    ):
        return await main_routes.retrieve_image_data(cleaned)
    try:
        return base64.b64decode(cleaned)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc


def _normalize_tool_aspect_ratio(aspect_ratio: Optional[str]) -> Optional[str]:
    if not aspect_ratio:
        return None
    raw = str(aspect_ratio).strip()
    return ASPECT_RATIO_MAP.get(raw) or ASPECT_RATIO_MAP.get(raw.lower()) or raw


async def _prepare_flow_image_tool_context(
    *,
    model_for_tier: Optional[str] = None,
    media_id: Optional[str] = None,
    image: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    require_media: bool = False,
):
    handler = main_routes._ensure_generation_handler()
    token = await handler.load_balancer.select_token(
        for_image_generation=True,
        model=model_for_tier,
        reserve=False,
        enforce_concurrency_filter=False,
        track_pending=False,
    )
    if not token:
        reason = None
        if hasattr(handler.load_balancer, "get_unavailable_reason"):
            reason = await handler.load_balancer.get_unavailable_reason(
                for_image_generation=True,
                model=model_for_tier,
            )
        raise HTTPException(status_code=503, detail=reason or "No available Flow token")

    token = await handler.token_manager.ensure_valid_token(token)
    if not token:
        raise HTTPException(status_code=503, detail="Failed to validate Flow token")

    project_id = await handler.token_manager.ensure_project_exists(token.id)
    resolved_media_id = (media_id or "").strip() or None
    if not resolved_media_id and image:
        image_bytes = await _load_flow_tool_image_bytes(image)
        upload_aspect = _normalize_tool_aspect_ratio(aspect_ratio) or "IMAGE_ASPECT_RATIO_LANDSCAPE"
        resolved_media_id = await handler.flow_client.upload_image(
            token.at,
            image_bytes,
            upload_aspect,
            project_id=project_id,
            token_id=token.id,
            google_cookies=getattr(token, "google_cookies", None),
        )
    if require_media and not resolved_media_id:
        raise HTTPException(
            status_code=400, detail="Either mediaId or image must be provided"
        )
    return handler, token, project_id, resolved_media_id


@router.post("/v1/flow/images/segments")
async def flow_segment_image(
    request: FlowMediaToolRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Run Flow CsdYNb object segmentation on an uploaded or existing mediaId."""
    handler, token, project_id, resolved_media_id = await _prepare_flow_image_tool_context(
        model_for_tier="gemini-flow-segments",
        media_id=request.mediaId,
        image=request.image,
        aspect_ratio=request.aspectRatio,
        require_media=True,
    )
    result = await handler.flow_client.segment_image(
        token.at,
        project_id,
        resolved_media_id,
        token_id=token.id,
        google_cookies=getattr(token, "google_cookies", None),
    )
    return {"mediaId": resolved_media_id, **result}


@router.post("/v1/flow/images/decompose-layers")
async def flow_decompose_image_layers(
    request: FlowMediaToolRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Run Flow b7qELb decompose-image-layers on an uploaded or existing mediaId."""
    handler, token, project_id, resolved_media_id = await _prepare_flow_image_tool_context(
        model_for_tier="gemini-flow-layers",
        media_id=request.mediaId,
        image=request.image,
        aspect_ratio=request.aspectRatio,
        require_media=True,
    )
    result = await handler.flow_client.decompose_image_layers(
        token.at,
        project_id,
        resolved_media_id,
        prompt=request.prompt,
        token_id=token.id,
        google_cookies=getattr(token, "google_cookies", None),
    )
    return {"mediaId": resolved_media_id, **result}


@router.post("/v1/flow/images/svg")
async def flow_generate_svg(
    request: FlowSvgGenerateRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Run Flow NY6MHc layered SVG generation."""
    if not str(request.prompt or "").strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    handler, token, project_id, source_media_id = await _prepare_flow_image_tool_context(
        model_for_tier="gemini-flow-svg",
        media_id=request.mediaId,
        image=request.image,
        aspect_ratio=request.aspectRatio,
        require_media=False,
    )
    return await handler.flow_client.generate_svg_layers(
        token.at,
        project_id,
        request.prompt,
        aspect_ratio=_normalize_tool_aspect_ratio(request.aspectRatio),
        source_media_id=source_media_id,
        reference_media_ids=request.referenceMediaIds,
        token_id=token.id,
        google_cookies=getattr(token, "google_cookies", None),
    )


@router.get("/v1/flow/images/svg/{media_id}")
async def flow_get_svg(
    media_id: str,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Retrieve a Flow layered SVG via IeYTke."""
    handler, token, project_id, _ = await _prepare_flow_image_tool_context(
        model_for_tier="gemini-flow-svg",
        media_id=media_id,
        require_media=True,
    )
    return await handler.flow_client.get_svg_layers(
        token.at,
        project_id,
        media_id,
        token_id=token.id,
        google_cookies=getattr(token, "google_cookies", None),
    )


@router.post("/v1/flow/images/upsample")
async def flow_upsample_image(
    request: FlowUpsampleRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Upsample a Flow image to 2K (SPrCad), 4K (SPrCad), or 8K (LcEY2c)."""
    res_lower = str(request.resolution or "2k").strip().lower()
    if "8k" in res_lower or res_lower == "e":
        target_res = "UPSAMPLE_IMAGE_RESOLUTION_E"
        tier_model = "gemini-3.1-flash-image-landscape-8k"
    elif "4k" in res_lower:
        target_res = "UPSAMPLE_IMAGE_RESOLUTION_4K"
        tier_model = "gemini-3.1-flash-image-landscape-4k"
    else:
        target_res = "UPSAMPLE_IMAGE_RESOLUTION_2K"
        tier_model = "gemini-3.1-flash-image-landscape-2k"

    handler, token, project_id, resolved_media_id = await _prepare_flow_image_tool_context(
        model_for_tier=tier_model,
        media_id=request.mediaId,
        image=request.image,
        aspect_ratio=request.aspectRatio,
        require_media=True,
    )
    upscaled = await handler.flow_client.upsample_image(
        token.at,
        project_id,
        resolved_media_id,
        target_resolution=target_res,
        user_paygate_tier=getattr(token, "user_paygate_tier", None) or "PAYGATE_TIER_NOT_PAID",
        token_id=token.id,
        google_cookies=getattr(token, "google_cookies", None),
    )
    return {
        "mediaId": resolved_media_id,
        "resolution": target_res,
        "result": upscaled,
    }
