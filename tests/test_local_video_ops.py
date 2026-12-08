import asyncio
import json
import tempfile
import unittest

from fastapi.responses import JSONResponse

from src.core.database import Database
from src.services.local_video_ops import (
    LocalVideoOperationManager,
    stream_json_with_keepalive,
)


class _FakeHandler:
    def __init__(self, db: Database):
        self.db = db
        self.submit_gate = asyncio.Event()
        self.submit_result = "operations/upstream-123"
        self.submit_error = None
        self.submit_calls = []
        self.poll_calls = []
        self.poll_response = {
            "name": "operations/upstream-123",
            "done": True,
            "response": {"generateVideoResponse": {"generatedSamples": [{"uri": "/tmp/v.mp4"}]}},
        }

    async def submit_gemini_video(self, *args, **kwargs):
        self.submit_calls.append((args, kwargs))
        await self.submit_gate.wait()
        if self.submit_error is not None:
            raise self.submit_error
        return self.submit_result

    async def get_gemini_video_operation(self, name: str):
        self.poll_calls.append(name)
        if name == "operations/upstream-123" or name == "operations/raw-legacy":
            return dict(self.poll_response, name=name)
        return None


class LocalVideoOperationManagerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Database(db_path=f"{self._tmp.name}/flow.db")
        await self.db.init_db()
        self.handler = _FakeHandler(self.db)
        self.mgr = LocalVideoOperationManager()

    async def asyncTearDown(self):
        for task in list(self.mgr._inflight.values()):
            task.cancel()
        self._tmp.cleanup()

    async def test_immediate_return_then_delegate_to_upstream_operation(self):
        started = await self.mgr.start_local_operation(
            self.handler,
            model="omni_1_2",
            prompt="hello",
            images=[],
            reference_images=[b"img1"],
        )
        local_name = started["name"]
        self.assertTrue(local_name.startswith("operations/"))
        self.assertFalse(started["done"])

        # While blocked in background, polling returns done=False without hitting upstream poll
        pending = await self.mgr.get_local_operation(self.handler, local_name)
        self.assertEqual(pending, {"name": local_name, "done": False})
        self.assertEqual(self.handler.poll_calls, [])

        # Unblock background submission
        self.handler.submit_gate.set()
        await asyncio.sleep(0.05)

        completed = await self.mgr.get_local_operation(self.handler, local_name)
        self.assertTrue(completed["done"])
        self.assertEqual(completed["name"], local_name)
        self.assertEqual(self.handler.poll_calls, ["operations/upstream-123"])
        self.assertEqual(self.handler.submit_calls[0][1]["reference_images"], [b"img1"])

    async def test_background_value_error_maps_to_503(self):
        self.handler.submit_error = ValueError("No available video token")
        self.handler.submit_gate.set()

        started = await self.mgr.start_local_operation(self.handler, model="omni_1_2", prompt="p", images=[])
        await asyncio.sleep(0.05)

        res = await self.mgr.get_local_operation(self.handler, started["name"])
        self.assertTrue(res["done"])
        self.assertEqual(res["error"]["code"], 503)
        self.assertEqual(res["error"]["status"], "UNAVAILABLE")

    async def test_background_model_access_denied_maps_to_403(self):
        self.handler.submit_error = RuntimeError("MODEL_ACCESS_DENIED: tier too low")
        self.handler.submit_gate.set()

        started = await self.mgr.start_local_operation(self.handler, model="omni_1_2", prompt="p", images=[])
        await asyncio.sleep(0.05)

        res = await self.mgr.get_local_operation(self.handler, started["name"])
        self.assertTrue(res["done"])
        self.assertEqual(res["error"]["code"], 403)
        self.assertEqual(res["error"]["status"], "PERMISSION_DENIED")

    async def test_restart_interrupts_submitting_operation_cleanly(self):
        started = await self.mgr.start_local_operation(self.handler, model="omni_1_2", prompt="p", images=[])
        # Simulate process restart with a fresh manager (empty _inflight)
        restarted_mgr = LocalVideoOperationManager()
        res = await restarted_mgr.get_local_operation(self.handler, started["name"])
        self.assertTrue(res["done"])
        self.assertEqual(res["error"]["code"], 503)
        self.assertIn("restart", res["error"]["message"].lower())

    async def test_unknown_local_id_falls_back_to_upstream_operation(self):
        res = await self.mgr.get_local_operation(self.handler, "operations/raw-legacy")
        self.assertIsNotNone(res)
        self.assertEqual(res["name"], "operations/raw-legacy")
        self.assertEqual(self.handler.poll_calls, ["operations/raw-legacy"])


class KeepAliveStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_emits_whitespace_and_valid_json(self):
        async def slow_work():
            await asyncio.sleep(0.06)
            return {"ok": True, "msg": "中文"}

        chunks = []
        async for chunk in stream_json_with_keepalive(slow_work, interval=0.02):
            chunks.append(chunk)

        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0], b" ")
        parsed = json.loads(b"".join(chunks).decode("utf-8"))
        self.assertEqual(parsed, {"ok": True, "msg": "中文"})

    async def test_supports_json_response_object(self):
        async def error_work():
            return JSONResponse(status_code=400, content={"error": {"code": 400, "message": "bad"}})

        raw = b"".join([c async for c in stream_json_with_keepalive(error_work, interval=0.05)])
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["error"]["code"], 400)

    async def test_cancels_task_on_early_disconnect(self):
        cancelled = asyncio.Event()

        async def long_work():
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        gen = stream_json_with_keepalive(long_work, interval=0.02)
        first = await gen.__anext__()
        self.assertEqual(first, b" ")
        await gen.aclose()
        await asyncio.wait_for(cancelled.wait(), timeout=1.0)


if __name__ == "__main__":
    unittest.main()
