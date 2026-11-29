"""Loopback-only chat server with bounded generation and real token streaming."""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from rag_assistant.config import (
    load_embedding_settings,
    load_generation_settings,
    load_retrieval_settings,
)
from rag_assistant.embeddings import load_embedding_model
from rag_assistant.generation import (
    stream_answer,
    translate_retrieval_query,
    _load_ollama_client,
)
from rag_assistant.retrieval import load_retrieval_data, search_chunks


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=12000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=12)
    library: Literal["all", "pandas", "scikit-learn"] = "all"
    strategy: Literal["hybrid", "dense", "bm25"] = "hybrid"


class Engine:
    def __init__(self, root: Path):
        self.root = root
        self.model = None
        self.data = None
        settings = root / "config/settings.toml"
        self.embedding = load_embedding_settings(settings)
        self.generation = load_generation_settings(settings)
        self.retrieval = load_retrieval_settings(settings)
        self.busy = threading.Lock()

    def events(self, payload: ChatRequest, cancelled: threading.Event):
        started = perf_counter()
        yield {"type": "status", "text": "Chargement des ressources locales…"}
        if self.data is None:
            self.data = load_retrieval_data(
                self.root / "data/processed/chunks.jsonl",
                self.root / "artifacts/embeddings/chunk_embeddings.npz",
                self.root / "artifacts/faiss/chunks.index",
            )
        if self.model is None:
            self.model = load_embedding_model(self.embedding)
        if cancelled.is_set():
            return
        question = payload.question.strip()
        previous = [turn.content for turn in payload.history if turn.role == "user"][
            -2:
        ]
        if previous:
            yield {"type": "status", "text": "Prise en compte de la conversation…"}
            client = _load_ollama_client(self.generation.timeout_seconds)
            try:
                prompt = (
                    (self.root / "prompts/rewrite.txt")
                    .read_text(encoding="utf-8")
                    .format(
                        history=json.dumps(previous, ensure_ascii=False),
                        question=question,
                    )
                )
                response = client.chat(
                    model=self.generation.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    options={
                        "temperature": 0,
                        "num_predict": 120,
                        "num_ctx": self.generation.context_window,
                    },
                    keep_alive=self.generation.keep_alive_seconds,
                    **(
                        {"think": self.generation.think}
                        if self.generation.think is not None
                        else {}
                    ),
                )
                rewritten = response.message.content.strip()
                if rewritten and len(rewritten) <= 1000:
                    question = rewritten
            finally:
                client.close()
        if cancelled.is_set():
            return
        yield {"type": "status", "text": "Recherche dans la documentation…"}
        query = translate_retrieval_query(question, self.generation)
        settings = replace(
            self.retrieval,
            strategy=payload.strategy,
            library=None if payload.library == "all" else payload.library,
        )
        chunks = search_chunks(
            query,
            self.root / "data/processed/chunks.jsonl",
            self.root / "artifacts/embeddings/chunk_embeddings.npz",
            self.root / "artifacts/faiss/chunks.index",
            self.embedding,
            settings,
            self.model,
            self.data,
        )
        yield {
            "type": "retrieval",
            "query": query,
            "count": len(chunks),
            "seconds": round(perf_counter() - started, 2),
        }
        yield {"type": "status", "text": "Vérification des passages et rédaction…"}
        if cancelled.is_set():
            return
        stream = stream_answer(
            question, chunks, self.generation, self.root / "prompts/answer.txt", query
        )
        try:
            for event in stream:
                if cancelled.is_set():
                    return
                if event["type"] == "done":
                    event["seconds"] = round(perf_counter() - started, 2)
                yield event
        finally:
            stream.close()


def create_app(root: Path, engine=None) -> FastAPI:
    app = FastAPI(title="DataLens", docs_url="/api/docs", redoc_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )
    service = engine or Engine(root)
    assets = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=assets), name="static")

    @app.get("/")
    def home():
        return FileResponse(assets / "index.html")

    @app.get("/api/health")
    async def health():
        model = service.generation.model_name
        try:
            async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
                response = await client.get("http://127.0.0.1:11434/api/tags")
                response.raise_for_status()
                available = model in [
                    m["name"] for m in response.json().get("models", [])
                ]
        except (httpx.HTTPError, ValueError, KeyError):
            available = False
        artifacts = all(
            (root / name).exists()
            for name in (
                "data/processed/chunks.jsonl",
                "artifacts/embeddings/chunk_embeddings.npz",
                "artifacts/faiss/chunks.index",
            )
        )
        return {
            "ready": available and artifacts,
            "model": model,
            "ollama": available,
            "index": artifacts,
            "busy": service.busy.locked(),
        }

    @app.post("/api/chat")
    async def chat(payload: ChatRequest, request: Request):
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            raise HTTPException(403, "Cross-origin requests are not allowed.")
        if not payload.question.strip():
            raise HTTPException(422, "Question must not be blank.")
        if not service.busy.acquire(blocking=False):
            raise HTTPException(
                409, "Une réponse est en cours. Réessayez dans quelques instants."
            )
        cancelled = threading.Event()
        events = queue.Queue(maxsize=128)

        def send(event):
            while not cancelled.is_set():
                try:
                    events.put(event, timeout=0.1)
                    return
                except queue.Full:
                    pass

        def produce():
            try:
                for event in service.events(payload, cancelled):
                    if cancelled.is_set():
                        break
                    send(event)
            except Exception as error:
                # Operational failures are sent as typed events, never as successful answers.
                send({"type": "error", "text": str(error)[:500]})
            finally:
                service.busy.release()
                send(None)

        threading.Thread(target=produce, daemon=True).start()

        async def body():
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = events.get_nowait()
                    except queue.Empty:
                        await asyncio.sleep(0.04)
                        continue
                    if event is None:
                        break
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            finally:
                cancelled.set()

        return StreamingResponse(
            body(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return app
