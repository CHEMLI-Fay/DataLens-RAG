"""API contract checks without loading models or contacting Ollama."""

import json
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest

from fastapi.testclient import TestClient
from rag_assistant.web import create_app


class FakeEngine:
    def __init__(self):
        self.busy = threading.Lock()
        self.generation = SimpleNamespace(model_name="test")

    def events(self, payload, cancelled):
        yield {"type": "status", "text": "Searching"}
        yield {"type": "sources", "sources": []}
        yield {"type": "token", "text": "First "}
        yield {"type": "token", "text": "second."}
        yield {"type": "done", "answer": "First second."}


class WebTests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.client = TestClient(
            create_app(Path(__file__).resolve().parents[1], self.engine)
        )

    def test_ui_and_assets_are_served(self):
        self.assertIn("DataLens", self.client.get("/").text)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)

    def test_stream_has_ordered_tokens_and_completion(self):
        response = self.client.post("/api/chat", json={"question": "Pipeline?"})
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual(
            "".join(e["text"] for e in events if e["type"] == "token"), "First second."
        )
        self.assertEqual(events[-1]["type"], "done")
        self.assertFalse(self.engine.busy.locked())

    def test_invalid_input_rejected(self):
        for payload in (
            {"question": " "},
            {"question": "x" * 2001},
            {"question": "a", "library": "other"},
        ):
            self.assertEqual(
                self.client.post("/api/chat", json=payload).status_code, 422
            )

    def test_cross_origin_and_unknown_host_rejected(self):
        self.assertEqual(
            self.client.post(
                "/api/chat",
                json={"question": "a"},
                headers={"origin": "https://evil.example"},
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.get("/", headers={"host": "evil.example"}).status_code, 400
        )

    def test_concurrent_generation_gets_busy_response(self):
        self.engine.busy.acquire()
        try:
            self.assertEqual(
                self.client.post("/api/chat", json={"question": "a"}).status_code, 409
            )
        finally:
            self.engine.busy.release()

    def test_generation_failure_is_an_error_event(self):
        def fail(*args):
            raise RuntimeError("Model unavailable")
            yield

        self.engine.events = fail
        response = self.client.post("/api/chat", json={"question": "a"})
        self.assertEqual(json.loads(response.text)["type"], "error")
        self.assertFalse(self.engine.busy.locked())
