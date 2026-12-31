"""Route-layer tests for PR #240 client disconnect cancellation and SSE keepalives."""

import asyncio
import contextvars
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException

from src.api import routes
from src.core.models import (
    ChatCompletionRequest,
    ChatMessage,
    GeminiContent,
    GeminiGenerateContentRequest,
    GeminiPart,
)


class FakeDisconnectRequest:
    def __init__(self, headers=None, disconnect_after=None):
        self.headers = headers or {"host": "localhost", "x-forwarded-proto": "http"}
        self.query_params = {}
        self.url = SimpleNamespace(scheme="http")
        self.disconnected = False
        self.calls = 0
        self.disconnect_after = disconnect_after

    async def is_disconnected(self) -> bool:
        self.calls += 1
        if self.disconnect_after is not None and self.calls >= self.disconnect_after:
            self.disconnected = True
        return self.disconnected


class TestRequestDisconnectHelper(unittest.IsolatedAsyncioTestCase):
    async def test_is_request_disconnected_handles_none_mocks_and_errors(self):
        self.assertFalse(await routes._is_request_disconnected(None))
        self.assertFalse(
            await routes._is_request_disconnected(SimpleNamespace(headers={}))
        )
        # MagicMock/AsyncMock default return values are truthy mocks, not boolean True.
        self.assertFalse(await routes._is_request_disconnected(MagicMock()))
        async_req = SimpleNamespace(is_disconnected=AsyncMock())
        self.assertFalse(await routes._is_request_disconnected(async_req))

        broken_req = SimpleNamespace(
            is_disconnected=AsyncMock(side_effect=RuntimeError("boom"))
        )
        self.assertFalse(await routes._is_request_disconnected(broken_req))

        sync_true = SimpleNamespace(is_disconnected=lambda: True)
        self.assertTrue(await routes._is_request_disconnected(sync_true))

        async_true = SimpleNamespace(is_disconnected=AsyncMock(return_value=True))
        self.assertTrue(await routes._is_request_disconnected(async_true))


class TestSSEKeepaliveAndDisconnect(unittest.IsolatedAsyncioTestCase):
    async def test_sse_keepalive_emitted_while_sleeping_then_yields_payload(self):
        closed = False
        release_payload = asyncio.Event()

        async def slow_gen():
            nonlocal closed
            try:
                await release_payload.wait()
                yield 'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            finally:
                closed = True

        req = FakeDisconnectRequest()
        items = []
        keepalive_count = 0
        with patch.dict(os.environ, {"FLOW2API_SSE_KEEPALIVE_SECONDS": "0.01"}):
            async for is_keepalive, chunk in routes._iter_with_keepalive(
                slow_gen(), raw_request=req
            ):
                items.append((is_keepalive, chunk))
                if is_keepalive:
                    keepalive_count += 1
                    if keepalive_count >= 2:
                        release_payload.set()

        keepalives = [chunk for is_ka, chunk in items if is_ka]
        payloads = [chunk for is_ka, chunk in items if not is_ka]
        self.assertGreaterEqual(len(keepalives), 2)
        self.assertTrue(all(k == ": keepalive\n\n" for k in keepalives))
        self.assertEqual(
            payloads, ['data: {"choices":[{"delta":{"content":"hello"}}]}\n\n']
        )
        self.assertTrue(closed)

    async def test_disconnect_check_interval_prefers_shared_env_with_legacy_fallback(self):
        with patch.dict(
            os.environ,
            {
                "FLOW2API_DISCONNECT_CHECK_SECONDS": "0.25",
                "FLOW2API_NON_STREAM_DISCONNECT_CHECK_SECONDS": "0.75",
            },
            clear=False,
        ):
            self.assertEqual(routes._get_disconnect_check_interval(), 0.25)

        with patch.dict(
            os.environ,
            {
                "FLOW2API_DISCONNECT_CHECK_SECONDS": "",
                "FLOW2API_NON_STREAM_DISCONNECT_CHECK_SECONDS": "0.75",
            },
            clear=False,
        ):
            self.assertEqual(routes._get_disconnect_check_interval(), 0.75)

    async def test_sse_openai_disconnect_cancels_and_closes_without_done(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()
        closed = asyncio.Event()

        async def hanging_gen(**kwargs):
            started.set()
            try:
                await asyncio.sleep(10.0)
                yield 'data: {"choices":[{"delta":{"content":"never"}}]}\n\n'
            except asyncio.CancelledError:
                cancelled.set()
                raise
            finally:
                closed.set()

        fake_handler = SimpleNamespace(handle_generation=hanging_gen)
        req = FakeDisconnectRequest()

        async def trigger_disconnect():
            await started.wait()
            await asyncio.sleep(0.03)
            req.disconnected = True

        body = ChatCompletionRequest(
            model="gemini-3.1-flash-image-landscape",
            messages=[ChatMessage(role="user", content="draw a lighthouse")],
            stream=True,
        )

        with patch.object(routes, "generation_handler", fake_handler), patch.dict(
            os.environ,
            {
                "FLOW2API_SSE_KEEPALIVE_SECONDS": "15.0",
                "FLOW2API_NON_STREAM_DISCONNECT_CHECK_SECONDS": "0.02",
            },
        ):
            disc_task = asyncio.create_task(trigger_disconnect())
            try:
                response = await routes.create_chat_completion(body, req)
                chunks = [chunk async for chunk in response.body_iterator]
            finally:
                await disc_task

        self.assertTrue(cancelled.is_set())
        self.assertTrue(closed.is_set())
        self.assertFalse(any("[DONE]" in c for c in chunks))
        self.assertEqual(chunks, [])

    async def test_sse_gemini_disconnect_cancels_and_closes_generator(self):
        started = asyncio.Event()
        closed = asyncio.Event()

        async def hanging_gen(**kwargs):
            started.set()
            try:
                await asyncio.sleep(10.0)
                yield 'data: {"choices":[{"delta":{"content":"never"}}]}\n\n'
            finally:
                closed.set()

        fake_handler = SimpleNamespace(handle_generation=hanging_gen)
        req = FakeDisconnectRequest()

        async def trigger_disconnect():
            await started.wait()
            await asyncio.sleep(0.03)
            req.disconnected = True

        gem_req = GeminiGenerateContentRequest(
            contents=[GeminiContent(role="user", parts=[GeminiPart(text="ocean")])]
        )

        with patch.object(routes, "generation_handler", fake_handler), patch.dict(
            os.environ,
            {
                "FLOW2API_SSE_KEEPALIVE_SECONDS": "0.02",
                "FLOW2API_NON_STREAM_DISCONNECT_CHECK_SECONDS": "0.02",
            },
        ):
            disc_task = asyncio.create_task(trigger_disconnect())
            try:
                response = await routes.stream_generate_content(
                    "gemini-3.1-flash-image-landscape", gem_req, req
                )
                chunks = [chunk async for chunk in response.body_iterator]
            finally:
                await disc_task

        self.assertTrue(closed.is_set())
        self.assertTrue(all(c == ": keepalive\n\n" for c in chunks))

    async def test_gemini_keepalive_during_slow_image_conversion(self):
        converting, finish = asyncio.Event(), asyncio.Event()

        async def generation(**kwargs):
            yield 'data: {"choices":[{"delta":{"content":"image"}}]}'

        async def convert(*args):
            converting.set()
            await finish.wait()
            return "converted"

        request = routes.NormalizedGenerationRequest(
            model="omni_1_2_8s", prompt="", images=[]
        )
        with (
            patch.object(
                routes, "generation_handler", SimpleNamespace(handle_generation=generation)
            ),
            patch.object(routes, "_convert_openai_stream_chunk_to_gemini_event", convert),
            patch.dict(os.environ, {"FLOW2API_SSE_KEEPALIVE_SECONDS": "0.02"}),
        ):
            stream = routes._iterate_gemini_stream(request, "omni_1_2_8s")
            try:
                first = asyncio.create_task(stream.__anext__())
                await asyncio.wait_for(converting.wait(), 1)
                self.assertTrue(
                    (await asyncio.wait_for(first, 0.5)).startswith(": keepalive")
                )
                finish.set()
                events = [chunk async for chunk in stream if not chunk.startswith(":")]
                self.assertEqual(events, ["converted"])
            finally:
                finish.set()
                await stream.aclose()

    async def test_gemini_error_chunk_closes_upstream_generator_cleanly(self):
        closed = asyncio.Event()

        async def failing_gen(**kwargs):
            try:
                yield json.dumps({"error": {"status_code": 400, "message": "bad input"}})
                yield 'data: {"choices":[{"delta":{"content":"should-not-reach"}}]}\n\n'
            finally:
                closed.set()

        request = routes.NormalizedGenerationRequest(
            model="gemini-3.1-flash-image-landscape", prompt="test", images=[]
        )
        with patch.object(
            routes, "generation_handler", SimpleNamespace(handle_generation=failing_gen)
        ):
            events = [
                chunk
                async for chunk in routes._iterate_gemini_stream(
                    request, "gemini-3.1-flash-image-landscape"
                )
            ]

        self.assertEqual(len(events), 1)
        payload = json.loads(events[0][6:])
        self.assertEqual(payload["error"]["code"], 400)
        self.assertEqual(payload["error"]["status"], "INVALID_ARGUMENT")
        self.assertTrue(closed.is_set())

    async def test_item_ready_during_keepalive_send_is_delivered(self):
        ready = asyncio.Event()
        sent = asyncio.Event()

        async def stream():
            await ready.wait()
            sent.set()
            yield "terminal"

        iterator = routes._iter_with_keepalive(stream(), keepalive_interval=0.01)
        try:
            self.assertTrue((await iterator.__anext__())[0])
            ready.set()
            await asyncio.wait_for(sent.wait(), 1)
            self.assertEqual(await iterator.__anext__(), (False, "terminal"))
        finally:
            await iterator.aclose()

    async def test_iter_with_keepalive_early_break_closes_without_runtime_error(self):
        cancelled = asyncio.Event()
        closed = asyncio.Event()

        async def slow_gen():
            try:
                await asyncio.sleep(10.0)
                yield "never"
            except asyncio.CancelledError:
                cancelled.set()
                raise
            finally:
                closed.set()

        stream = routes._iter_with_keepalive(
            slow_gen(), raw_request=None, keepalive_interval=0.02
        )
        got_keepalive = False
        try:
            async for is_ka, chunk in stream:
                if is_ka and chunk == ": keepalive\n\n":
                    got_keepalive = True
                    break
        finally:
            await stream.aclose()

        self.assertTrue(got_keepalive)
        self.assertTrue(cancelled.is_set())
        self.assertTrue(closed.is_set())

    async def test_iter_with_keepalive_preserves_contextvars_across_yields_and_close(self):
        cv = contextvars.ContextVar("test_keepalive_ctx", default="unset")
        reset_ok = False

        async def multi_yield_gen():
            nonlocal reset_ok
            tok = cv.set("active")
            try:
                await asyncio.sleep(0.03)
                yield f"chunk-1:{cv.get()}"
                await asyncio.sleep(0.03)
                yield f"chunk-2:{cv.get()}"
            finally:
                cv.reset(tok)
                reset_ok = True

        req = FakeDisconnectRequest()
        items = []
        async for is_keepalive, payload in routes._iter_with_keepalive(
            multi_yield_gen(), raw_request=req, keepalive_interval=0.015
        ):
            if not is_keepalive:
                items.append(payload)

        self.assertEqual(items, ["chunk-1:active", "chunk-2:active"])
        self.assertTrue(reset_ok)
        self.assertEqual(cv.get(), "unset")


class TestNonStreamDisconnectCancellation(unittest.IsolatedAsyncioTestCase):
    async def test_non_stream_disconnect_cancels_generator_and_returns_499(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()
        closed = asyncio.Event()

        async def slow_gen(**kwargs):
            started.set()
            try:
                await asyncio.sleep(10.0)
                yield json.dumps({"choices": [{"message": {"content": "late"}}]})
            except asyncio.CancelledError:
                cancelled.set()
                raise
            finally:
                closed.set()

        fake_handler = SimpleNamespace(handle_generation=slow_gen)
        req = FakeDisconnectRequest()

        async def trigger_disconnect():
            await started.wait()
            await asyncio.sleep(0.03)
            req.disconnected = True

        with patch.object(routes, "generation_handler", fake_handler), patch.dict(
            os.environ, {"FLOW2API_NON_STREAM_DISCONNECT_CHECK_SECONDS": "0.02"}
        ):
            disc_task = asyncio.create_task(trigger_disconnect())
            try:
                with self.assertRaises(HTTPException) as ctx:
                    await routes._collect_non_stream_result(
                        "gemini-3.1-flash-image-landscape",
                        "sunset",
                        [],
                        raw_request=req,
                    )
                self.assertEqual(ctx.exception.status_code, 499)
            finally:
                await disc_task

        self.assertTrue(cancelled.is_set())
        self.assertTrue(closed.is_set())

    async def test_non_stream_caller_cancellation_propagates_instead_of_499(self):
        started = asyncio.Event()
        cleanup_started = asyncio.Event()
        cleanup_finished = asyncio.Event()

        async def slow_gen(**kwargs):
            started.set()
            try:
                await asyncio.sleep(10.0)
                yield "{}"
            finally:
                cleanup_started.set()
                await asyncio.sleep(0.1)
                cleanup_finished.set()

        fake_handler = SimpleNamespace(handle_generation=slow_gen)
        req = FakeDisconnectRequest()

        with patch.object(routes, "generation_handler", fake_handler), patch.dict(
            os.environ, {"FLOW2API_DISCONNECT_CHECK_SECONDS": "0.01"}
        ):
            task = asyncio.create_task(
                routes._collect_non_stream_result(
                    "gemini-3.1-flash-image-landscape",
                    "shutdown cancel",
                    [],
                    raw_request=req,
                )
            )
            await started.wait()
            req.disconnected = True
            await cleanup_started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        await asyncio.wait_for(cleanup_finished.wait(), timeout=1.0)

    async def test_non_stream_already_disconnected_short_circuits_before_generation(self):
        called = False

        async def should_not_run(**kwargs):
            nonlocal called
            called = True
            yield "{}"

        fake_handler = SimpleNamespace(handle_generation=should_not_run)
        req = FakeDisconnectRequest()
        req.disconnected = True

        with patch.object(routes, "generation_handler", fake_handler):
            with self.assertRaises(HTTPException) as ctx:
                await routes._collect_non_stream_result(
                    "gemini-3.1-flash-image-landscape",
                    "sunset",
                    [],
                    raw_request=req,
                )
            self.assertEqual(ctx.exception.status_code, 499)

        self.assertFalse(called)

    async def test_gemini_generate_content_returns_499_cancelled_payload_on_disconnect(self):
        req = FakeDisconnectRequest()
        req.disconnected = True
        fake_handler = SimpleNamespace(handle_generation=MagicMock())
        gem_req = GeminiGenerateContentRequest(
            contents=[GeminiContent(role="user", parts=[GeminiPart(text="cat")])]
        )

        with patch.object(routes, "generation_handler", fake_handler):
            response = await routes.generate_content(
                "gemini-3.1-flash-image-landscape", gem_req, req
            )

        self.assertEqual(response.status_code, 499)
        body = json.loads(response.body.decode("utf-8"))
        self.assertEqual(body["error"]["code"], 499)
        self.assertEqual(body["error"]["status"], "CANCELLED")
        fake_handler.handle_generation.assert_not_called()

    async def test_gemini_generate_content_preserves_json_keepalive_and_cleans_up_on_asgi_disconnect(
        self,
    ):
        # 1. Normal request returns valid JSON (whitespace keepalive compatible, no SSE prefix)
        async def fast_gen(**kwargs):
            yield json.dumps({"choices": [{"message": {"content": "hello world"}}]})

        gem_req = GeminiGenerateContentRequest(
            contents=[GeminiContent(role="user", parts=[GeminiPart(text="hi")])]
        )
        req = FakeDisconnectRequest()
        with patch.object(
            routes, "generation_handler", SimpleNamespace(handle_generation=fast_gen)
        ):
            resp = await routes.generate_content(
                "gemini-3.1-flash-image-landscape", gem_req, req
            )
            self.assertIsInstance(resp, routes._ClosingStreamingResponse)
            self.assertEqual(resp.media_type, "application/json")
            raw = b"".join([chunk async for chunk in resp.body_iterator])
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(
            parsed["candidates"][0]["content"]["parts"], [{"text": "hello world"}]
        )

        # 2. ASGI 2.3 disconnect during long generateContent cancels and closes generator cleanly
        started = asyncio.Event()
        cleanup_done = asyncio.Event()

        async def slow_gen(**kwargs):
            started.set()
            try:
                await asyncio.sleep(10.0)
                yield json.dumps({"choices": [{"message": {"content": "late"}}]})
            finally:
                await asyncio.sleep(0.02)
                cleanup_done.set()

        disconnect_trigger = asyncio.Event()

        async def receive():
            await disconnect_trigger.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        scope = {"type": "http", "asgi": {"spec_version": "2.3"}}
        with patch.object(
            routes, "generation_handler", SimpleNamespace(handle_generation=slow_gen)
        ), patch.dict(os.environ, {"FLOW2API_DISCONNECT_CHECK_SECONDS": "5.0"}):
            resp = await routes.generate_content(
                "gemini-3.1-flash-image-landscape", gem_req, FakeDisconnectRequest()
            )

            async def trigger():
                await started.wait()
                disconnect_trigger.set()

            trig_task = asyncio.create_task(trigger())
            try:
                await resp(scope, receive, send)
            finally:
                await trig_task

            self.assertTrue(cleanup_done.is_set())

    async def test_mock_and_none_raw_request_backward_compatibility(self):
        async def fast_gen(**kwargs):
            if kwargs.get("stream"):
                yield 'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            else:
                yield json.dumps({"choices": [{"message": {"content": "ok"}}]})

        fake_handler = SimpleNamespace(handle_generation=fast_gen)
        with patch.object(routes, "generation_handler", fake_handler):
            for raw in (
                None,
                SimpleNamespace(headers={"host": "localhost"}),
                MagicMock(headers={"host": "localhost"}),
            ):
                out = await routes._collect_non_stream_result(
                    "gemini-3.1-flash-image-landscape",
                    "compat",
                    [],
                    raw_request=raw,
                )
                self.assertIn('"ok"', out)

                norm = routes.NormalizedGenerationRequest(
                    model="gemini-3.1-flash-image-landscape",
                    prompt="compat",
                    images=[],
                )
                stream_chunks = [
                    c
                    async for c in routes._iterate_openai_stream(
                        norm, base_url_override=None, raw_request=raw
                    )
                ]
                self.assertEqual(stream_chunks[-1], "data: [DONE]\n\n")
                self.assertTrue(any('"ok"' in c for c in stream_chunks))


class TestClosingStreamingResponseASGI(unittest.IsolatedAsyncioTestCase):
    async def test_asgi_spec_2_3_disconnect_during_anext_closes_generator_before_return(
        self,
    ):
        started = asyncio.Event()
        cleanup_done = asyncio.Event()

        async def slow_gen(**kwargs):
            started.set()
            try:
                await asyncio.sleep(10.0)
                yield 'data: {"choices":[{"delta":{"content":"never"}}]}\n\n'
            finally:
                # Yield control to verify shielded cleanup survives Starlette's CancelScope.
                await asyncio.sleep(0.03)
                cleanup_done.set()

        fake_handler = SimpleNamespace(handle_generation=slow_gen)
        body = ChatCompletionRequest(
            model="gemini-3.1-flash-image-landscape",
            messages=[ChatMessage(role="user", content="asgi 2.3 anext disconnect")],
            stream=True,
        )
        req = FakeDisconnectRequest()
        disconnect_trigger = asyncio.Event()

        async def receive():
            await disconnect_trigger.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        scope = {"type": "http", "asgi": {"spec_version": "2.3"}}

        with patch.object(routes, "generation_handler", fake_handler), patch.dict(
            os.environ,
            {
                "FLOW2API_SSE_KEEPALIVE_SECONDS": "15.0",
                "FLOW2API_DISCONNECT_CHECK_SECONDS": "5.0",
            },
        ):
            resp = await routes.create_chat_completion(body, req)

            async def trigger():
                await started.wait()
                disconnect_trigger.set()

            trig_task = asyncio.create_task(trigger())
            try:
                await resp(scope, receive, send)
            finally:
                await trig_task

            self.assertTrue(cleanup_done.is_set())

    async def test_asgi_spec_2_3_disconnect_during_send_closes_generator_before_return(
        self,
    ):
        cleanup_done = asyncio.Event()
        send_blocked = asyncio.Event()
        disconnect_trigger = asyncio.Event()

        async def chunk_then_wait(**kwargs):
            try:
                yield 'data: {"choices":[{"delta":{"content":"progress-mid-send"}}]}\n\n'
                await asyncio.sleep(10.0)
            finally:
                await asyncio.sleep(0.03)
                cleanup_done.set()

        fake_handler = SimpleNamespace(handle_generation=chunk_then_wait)
        body = ChatCompletionRequest(
            model="gemini-3.1-flash-image-landscape",
            messages=[ChatMessage(role="user", content="asgi 2.3 send disconnect")],
            stream=True,
        )
        req = FakeDisconnectRequest()

        async def receive():
            await disconnect_trigger.wait()
            return {"type": "http.disconnect"}

        async def blocking_send(message):
            if message["type"] == "http.response.body" and b"progress-mid-send" in message.get(
                "body", b""
            ):
                send_blocked.set()
                await asyncio.sleep(10.0)

        scope = {"type": "http", "asgi": {"spec_version": "2.3"}}

        with patch.object(routes, "generation_handler", fake_handler), patch.dict(
            os.environ,
            {
                "FLOW2API_SSE_KEEPALIVE_SECONDS": "15.0",
                "FLOW2API_DISCONNECT_CHECK_SECONDS": "5.0",
            },
        ):
            resp = await routes.create_chat_completion(body, req)

            async def trigger():
                await send_blocked.wait()
                disconnect_trigger.set()

            trig_task = asyncio.create_task(trigger())
            try:
                await resp(scope, receive, blocking_send)
            finally:
                await trig_task

            self.assertTrue(cleanup_done.is_set())

    async def test_gemini_asgi_spec_2_3_disconnect_during_send_closes_generator_before_return(
        self,
    ):
        cleanup_done = asyncio.Event()
        send_blocked = asyncio.Event()
        disconnect_trigger = asyncio.Event()

        async def chunk_then_wait(**kwargs):
            try:
                yield 'data: {"choices":[{"delta":{"content":"gemini-progress-mid-send"}}]}\n\n'
                await asyncio.sleep(10.0)
            finally:
                await asyncio.sleep(0.03)
                cleanup_done.set()

        fake_handler = SimpleNamespace(handle_generation=chunk_then_wait)
        gem_req = GeminiGenerateContentRequest(
            contents=[GeminiContent(role="user", parts=[GeminiPart(text="gemini send")])]
        )
        req = FakeDisconnectRequest()

        async def receive():
            await disconnect_trigger.wait()
            return {"type": "http.disconnect"}

        async def blocking_send(message):
            if message["type"] == "http.response.body" and b"gemini-progress-mid-send" in message.get(
                "body", b""
            ):
                send_blocked.set()
                await asyncio.sleep(10.0)

        scope = {"type": "http", "asgi": {"spec_version": "2.3"}}

        with patch.object(routes, "generation_handler", fake_handler), patch.dict(
            os.environ,
            {
                "FLOW2API_SSE_KEEPALIVE_SECONDS": "15.0",
                "FLOW2API_DISCONNECT_CHECK_SECONDS": "5.0",
            },
        ):
            resp = await routes.stream_generate_content(
                "gemini-3.1-flash-image-landscape", gem_req, req
            )

            async def trigger():
                await send_blocked.wait()
                disconnect_trigger.set()

            trig_task = asyncio.create_task(trigger())
            try:
                await resp(scope, receive, blocking_send)
            finally:
                await trig_task

            self.assertTrue(cleanup_done.is_set())

    async def test_send_error_closes_sse_iterator_cleanly_before_propagating(self):
        cleanup_done = asyncio.Event()

        async def chunk_then_wait(**kwargs):
            try:
                yield 'data: {"choices":[{"delta":{"content":"first-chunk"}}]}\n\n'
                await asyncio.sleep(10.0)
            finally:
                await asyncio.sleep(0.02)
                cleanup_done.set()

        fake_handler = SimpleNamespace(handle_generation=chunk_then_wait)
        body = ChatCompletionRequest(
            model="gemini-3.1-flash-image-landscape",
            messages=[ChatMessage(role="user", content="send error")],
            stream=True,
        )
        req = FakeDisconnectRequest()

        async def receive():
            await asyncio.sleep(10.0)
            return {"type": "http.disconnect"}

        async def failing_send(message):
            if message["type"] == "http.response.body" and b"first-chunk" in message.get(
                "body", b""
            ):
                raise RuntimeError("broken pipe")

        scope = {"type": "http", "asgi": {"spec_version": "2.3"}}

        with patch.object(routes, "generation_handler", fake_handler):
            resp = await routes.create_chat_completion(body, req)
            with self.assertRaises(BaseException):
                await resp(scope, receive, failing_send)

        self.assertTrue(cleanup_done.is_set())

    async def test_preempted_disconnect_before_first_instruction_closes_iterator(self):
        closed = asyncio.Event()

        class TrackingAsyncIterator:
            def __aiter__(self):
                return self

            async def __anext__(self):
                await asyncio.sleep(10.0)
                return b"never"

            async def aclose(self):
                closed.set()

        resp = routes._ClosingStreamingResponse(
            TrackingAsyncIterator(), media_type="text/event-stream"
        )

        async def immediate_disconnect():
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        scope = {"type": "http", "asgi": {"spec_version": "2.3"}}
        await resp(scope, immediate_disconnect, send)
        self.assertTrue(closed.is_set())


if __name__ == "__main__":
    unittest.main()
