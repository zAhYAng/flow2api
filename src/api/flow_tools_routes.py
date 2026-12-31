"""Standalone zero-intrusion FastAPI routes for Flow editor RPC tools.

Endpoints:
- POST /v1/flow/images/segments         (CsdYNb object segmentation)
- POST /v1/flow/images/decompose-layers (b7qELb decompose image into layers)
- POST /v1/flow/images/svg              (NY6MHc generate layered SVG)
- GET  /v1/flow/images/svg/{media_id}   (IeYTke retrieve existing SVG)
- POST /v1/flow/images/crop             (sAVZzc crop image with normalized bounds)
- POST /v1/flow/images/upsample         (SPrCad 2K/4K or LcEY2c 8K upsample)
"""

import base64
import re
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from ..core.auth import verify_api_key_flexible
from ..core.logger import debug_logger
from ..core.model_resolver import ASPECT_RATIO_MAP
from ..core.models import Project
from . import routes as main_routes

router = APIRouter()

FLOW_RPC_INVALID_ARGUMENT_CODE_RE = re.compile(
    r"\bcode=(?:\[\s*3(?=\s*(?:[,\]\)]|$))|3\b(?!\.\d))",
    re.IGNORECASE,
)
FLOW_RPC_PERMISSION_DENIED_CODE_RE = re.compile(
    r"\bcode=(?:\[\s*7(?=\s*(?:[,\]\)]|$))|7\b(?!\.\d))",
    re.IGNORECASE,
)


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


class FlowCropRequest(BaseModel):
    mediaId: Optional[str] = None
    image: Optional[str] = None
    top: float = 0.0
    left: float = 0.0
    bottom: float = 1.0
    right: float = 1.0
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
        return await main_routes._load_image_bytes_from_uri(cleaned)
    try:
        return base64.b64decode(cleaned)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc


def _normalize_tool_aspect_ratio(aspect_ratio: Optional[str]) -> Optional[str]:
    if not aspect_ratio:
        return None
    raw = str(aspect_ratio).strip()
    return ASPECT_RATIO_MAP.get(raw) or ASPECT_RATIO_MAP.get(raw.lower()) or raw


def _raise_flow_image_tool_error(exc: Exception) -> None:
    """Translate structured Google Flow RPC rejections into clean HTTP responses."""
    msg = str(exc) or exc.__class__.__name__
    upper = msg.upper()
    if "FLOW_SDK_REQUIRED" in upper:
        raise HTTPException(
            status_code=422,
            detail=(
                "Google Flow rejected this RPC with FLOW_SDK_REQUIRED "
                "(account/project is not entitled to the Flow SVG SDK endpoint)."
            ),
        ) from exc
    if "MODEL_REQUIREMENT_MISMATCH" in upper:
        raise HTTPException(
            status_code=422,
            detail=(
                "Google Flow rejected this upsample request with MODEL_REQUIREMENT_MISMATCH "
                "(SPrCad upsampling requires a Flow-generated mediaId compatible with the requested resolution)."
            ),
        ) from exc
    if "INVALID_ARGUMENT" in upper or FLOW_RPC_INVALID_ARGUMENT_CODE_RE.search(msg):
        raise HTTPException(status_code=400, detail=msg) from exc
    if "PERMISSION_DENIED" in upper or FLOW_RPC_PERMISSION_DENIED_CODE_RE.search(msg):
        raise HTTPException(status_code=403, detail=msg) from exc
    raise HTTPException(status_code=502, detail=msg) from exc


async def _resolve_origin_project(
    handler, origin_project_id: Optional[str]
) -> Optional[Project]:
    """Resolve an active project by ID using token_manager or Wave 1 DB list_active_projects."""
    token_manager = getattr(handler, "token_manager", None)
    if token_manager is not None and hasattr(token_manager, "find_generation_project"):
        return await token_manager.find_generation_project(origin_project_id, None)
    if not origin_project_id:
        return None
    db = getattr(token_manager, "db", None) or getattr(handler, "db", None)
    if db is None or not hasattr(db, "list_active_projects"):
        raise ValueError("指定项目不存在或已停用")
    matches = await db.list_active_projects(project_id=origin_project_id)
    if not matches:
        raise ValueError("指定项目不存在或已停用")
    row = dict(matches[0])
    row.pop("is_current", None)
    return Project(**row)


async def _prepare_flow_image_tool_context(
    *,
    model_for_tier: Optional[str] = None,
    media_id: Optional[str] = None,
    image: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    require_media: bool = False,
):
    handler = main_routes._ensure_generation_handler()
    required_token_id = None
    origin_project_id = None
    resolved_media_id = (media_id or "").strip() or None
    if resolved_media_id and hasattr(handler.flow_client, "lookup_media_origin"):
        try:
            origin = await handler.flow_client.lookup_media_origin(resolved_media_id)
        except Exception as exc:
            debug_logger.log_warning(
                f"[FLOW_TOOL] Media origin lookup failed: {type(exc).__name__}"
            )
            raise HTTPException(status_code=503, detail="无法查询图片来源") from exc
        if origin:
            required_token_id = origin["token_id"]
            origin_project_id = origin["project_id"]
            try:
                project = await _resolve_origin_project(handler, origin_project_id)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail="图片来源项目不可用") from exc
            if not project or project.token_id != required_token_id:
                raise HTTPException(status_code=409, detail="图片来源与项目归属不匹配")

    token = await handler.load_balancer.select_token(
        for_image_generation=True,
        model=model_for_tier,
        reserve=False,
        enforce_concurrency_filter=False,
        track_pending=False,
        required_token_id=required_token_id,
    )
    if required_token_id is not None and (not token or token.id != required_token_id):
        raise HTTPException(status_code=503, detail="图片来源账号不可用")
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

    project_id = origin_project_id or await handler.token_manager.ensure_project_exists(
        token.id
    )
    if not resolved_media_id and image:
        image_bytes = await _load_flow_tool_image_bytes(image)
        upload_aspect = _normalize_tool_aspect_ratio(aspect_ratio) or "IMAGE_ASPECT_RATIO_LANDSCAPE"
        try:
            resolved_media_id = await handler.flow_client.upload_image(
                token.at,
                image_bytes,
                upload_aspect,
                project_id=project_id,
                token_id=token.id,
                google_cookies=getattr(token, "google_cookies", None),
            )
        except HTTPException:
            raise
        except Exception as exc:
            _raise_flow_image_tool_error(exc)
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
    try:
        result = await handler.flow_client.segment_image(
            token.at,
            project_id,
            resolved_media_id,
            token_id=token.id,
            google_cookies=getattr(token, "google_cookies", None),
        )
    except HTTPException:
        raise
    except Exception as exc:
        _raise_flow_image_tool_error(exc)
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
    try:
        result = await handler.flow_client.decompose_image_layers(
            token.at,
            project_id,
            resolved_media_id,
            prompt=request.prompt,
            token_id=token.id,
            google_cookies=getattr(token, "google_cookies", None),
        )
    except HTTPException:
        raise
    except Exception as exc:
        _raise_flow_image_tool_error(exc)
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
    try:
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
    except HTTPException:
        raise
    except Exception as exc:
        _raise_flow_image_tool_error(exc)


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
    try:
        return await handler.flow_client.get_svg_layers(
            token.at,
            project_id,
            media_id,
            token_id=token.id,
            google_cookies=getattr(token, "google_cookies", None),
        )
    except HTTPException:
        raise
    except Exception as exc:
        _raise_flow_image_tool_error(exc)


@router.post("/v1/flow/images/crop")
async def flow_crop_image(
    request: FlowCropRequest,
    api_key: str = Depends(verify_api_key_flexible),
):
    """Crop a Flow image using normalized bounds [top, left, bottom, right] in [0, 1] via sAVZzc."""
    if not (
        0.0 <= float(request.top) < float(request.bottom) <= 1.0
        and 0.0 <= float(request.left) < float(request.right) <= 1.0
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid crop bounds: require 0 <= top < bottom <= 1 and 0 <= left < right <= 1",
        )
    handler, token, project_id, resolved_media_id = await _prepare_flow_image_tool_context(
        model_for_tier="gemini-flow-segments",
        media_id=request.mediaId,
        image=request.image,
        aspect_ratio=request.aspectRatio,
        require_media=True,
    )
    try:
        return await handler.flow_client.crop_image(
            token.at,
            project_id,
            resolved_media_id,
            request.top,
            request.left,
            request.bottom,
            request.right,
            token_id=token.id,
            google_cookies=getattr(token, "google_cookies", None),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        _raise_flow_image_tool_error(exc)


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
    try:
        upscaled = await handler.flow_client.upsample_image(
            token.at,
            project_id,
            resolved_media_id,
            target_resolution=target_res,
            user_paygate_tier=getattr(token, "user_paygate_tier", None) or "PAYGATE_TIER_NOT_PAID",
            token_id=token.id,
            google_cookies=getattr(token, "google_cookies", None),
        )
    except HTTPException:
        raise
    except Exception as exc:
        _raise_flow_image_tool_error(exc)
    return {
        "mediaId": resolved_media_id,
        "resolution": target_res,
        "result": upscaled,
    }
