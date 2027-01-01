"""Thin, zero-intrusion async local operation wrapper and JSON keep-alive helper.

Keeps upstream GenerationHandler / Database / LoadBalancer untouched while:
1. Making Gemini `predictLongRunning` return a stable local operation ID immediately,
   preventing 20-30s gateway timeouts during multi-image upload + reCAPTCHA solving.
2. Persisting local->upstream operation mapping in a standalone SQLite table so
   service restarts never silently hang or double-charge submitting jobs.
3. Providing whitespace keep-alive streaming with clean ASGI disconnect cancellation
   for synchronous long-running JSON endpoints (e.g. `generateContent`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, AsyncGenerator, Awaitable, Callable, Dict, Optional

from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


def _map_submission_error(exc: Exception) -> tuple[int, str, str]:
    reason = " ".join(str(exc).split())[:500] or type(exc).__name__
    if getattr(exc, "status_code", None) == 410 or "deprecated_model_key" in reason.lower():
        return (
            410,
            "FAILED_PRECONDITION",
            f"Video model has been deprecated by Google Flow: {reason}",
        )
    if getattr(exc, "status_code", None) == 400:
        return 400, "INVALID_ARGUMENT", reason
    if isinstance(exc, ValueError):
        return 503, "UNAVAILABLE", str(exc) or "No available video token"
    if "MODEL_ACCESS_DENIED" in reason:
        return (
            403,
            "PERMISSION_DENIED",
            "Selected Flow account cannot access this video model; choose an available model or account",
        )
    return 502, "UNAVAILABLE", f"Video submission failed: {reason}"


class LocalVideoOperationManager:
    """Thin facade around GenerationHandler.submit_gemini_video / get_gemini_video_operation."""

    def __init__(self) -> None:
        self._inflight: Dict[str, asyncio.Task] = {}
        self._schema_locks: Dict[str, asyncio.Lock] = {}
        self._initialized_dbs: set[str] = set()

    async def _ensure_table(self, db: Any) -> None:
        db_key = str(getattr(db, "db_path", id(db)))
        if db_key in self._initialized_dbs:
            return
        lock = self._schema_locks.setdefault(db_key, asyncio.Lock())
        async with lock:
            if db_key in self._initialized_dbs:
                return
            async with db._connect(write=True) as conn:
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS local_video_ops (
                        local_id TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        upstream_name TEXT,
                        error_code INTEGER,
                        error_status TEXT,
                        error_message TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                await conn.commit()
            self._initialized_dbs.add(db_key)

    async def start_local_operation(
        self,
        handler: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Persist a local submitting operation and run upstream submission in background."""
        db = handler.db
        await self._ensure_table(db)

        local_id = str(uuid.uuid4())
        local_name = f"operations/{local_id}"

        async with db._connect(write=True) as conn:
            await conn.execute(
                """
                INSERT INTO local_video_ops (local_id, status)
                VALUES (?, 'submitting')
                """,
                (local_id,),
            )
            await conn.commit()

        async def _run_submit() -> None:
            try:
                upstream_name = await handler.submit_gemini_video(*args, **kwargs)
                async with db._connect(write=True) as conn:
                    await conn.execute(
                        """
                        UPDATE local_video_ops
                        SET status = 'processing',
                            upstream_name = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE local_id = ?
                        """,
                        (upstream_name, local_id),
                    )
                    await conn.commit()
            except Exception as exc:
                if not isinstance(exc, ValueError):
                    logger.exception("[GEMINI VIDEO] Background submission failed for %s", local_name)
                code, status_name, message = _map_submission_error(exc)
                try:
                    async with db._connect(write=True) as conn:
                        await conn.execute(
                            """
                            UPDATE local_video_ops
                            SET status = 'failed',
                                error_code = ?,
                                error_status = ?,
                                error_message = ?,
                                updated_at = CURRENT_TIMESTAMP
                            WHERE local_id = ?
                            """,
                            (code, status_name, message, local_id),
                        )
                        await conn.commit()
                except Exception:
                    logger.exception("[GEMINI VIDEO] Failed to persist local failure state for %s", local_name)

        task = asyncio.create_task(_run_submit(), name=f"local-video-op-{local_id}")
        self._inflight[local_id] = task
        task.add_done_callback(lambda _t, lid=local_id: self._inflight.pop(lid, None))

        return {"name": local_name, "done": False}

    async def get_local_operation(
        self,
        handler: Any,
        name: str,
    ) -> Optional[Dict[str, Any]]:
        """Resolve local operation state or delegate transparently to upstream operation polling."""
        db = handler.db
        await self._ensure_table(db)

        local_id = name.removeprefix("operations/")
        async with db._connect() as conn:
            cursor = await conn.execute(
                """
                SELECT status, upstream_name, error_code, error_status, error_message
                FROM local_video_ops
                WHERE local_id = ?
                """,
                (local_id,),
            )
            row = await cursor.fetchone()

        if row is None:
            # Backward compatibility: allow direct polling of raw upstream operation IDs.
            return await handler.get_gemini_video_operation(name)

        status, upstream_name, error_code, error_status, error_message = row

        if status == "submitting":
            inflight_task = self._inflight.get(local_id)
            if inflight_task is not None and not inflight_task.done():
                return {"name": name, "done": False}

            # Re-read once in case the background task just finished writing between queries.
            async with db._connect() as conn:
                cursor = await conn.execute(
                    """
                    SELECT status, upstream_name, error_code, error_status, error_message
                    FROM local_video_ops
                    WHERE local_id = ?
                    """,
                    (local_id,),
                )
                row = await cursor.fetchone()
            if row is None:
                return None
            status, upstream_name, error_code, error_status, error_message = row

            if status == "submitting":
                interrupted_msg = "Video submission was interrupted by a service restart before upstream acceptance"
                async with db._connect(write=True) as conn:
                    await conn.execute(
                        """
                        UPDATE local_video_ops
                        SET status = 'failed',
                            error_code = 503,
                            error_status = 'UNAVAILABLE',
                            error_message = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE local_id = ? AND status = 'submitting'
                        """,
                        (interrupted_msg, local_id),
                    )
                    await conn.commit()
                return {
                    "name": name,
                    "done": True,
                    "error": {
                        "code": 503,
                        "status": "UNAVAILABLE",
                        "message": interrupted_msg,
                    },
                }

        if status == "failed":
            return {
                "name": name,
                "done": True,
                "error": {
                    "code": error_code or 500,
                    "status": error_status or "INTERNAL",
                    "message": error_message or "Video submission failed",
                },
            }

        if not upstream_name:
            return None

        result = await handler.get_gemini_video_operation(upstream_name)
        if result is None:
            return None
        if isinstance(result, dict):
            result = dict(result)
            result["name"] = name
        return result


async def stream_json_with_keepalive(
    coro_fn: Callable[[], Awaitable[Any]],
    interval: float = 3.0,
) -> AsyncGenerator[bytes, None]:
    """Emit leading JSON whitespace while waiting for a long coroutine to finish.

    Leading spaces are valid RFC 8259 JSON and keep reverse proxies / FRP / NPM / CDN
    idle-timeout timers from dropping connections during 20s+ image/video generations.
    Cancels the underlying task cleanly if the client disconnects early.
    """
    task = asyncio.create_task(coro_fn())
    try:
        while not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=interval)
            except asyncio.TimeoutError:
                yield b" "
                continue

        result = task.result()
        if isinstance(result, JSONResponse):
            yield result.body
        elif isinstance(result, bytes):
            yield result
        elif isinstance(result, str):
            yield result.encode("utf-8")
        else:
            yield json.dumps(result, ensure_ascii=False).encode("utf-8")
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass


local_video_ops = LocalVideoOperationManager()
