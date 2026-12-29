"""Property graph API: graph queries and cited answers.

    make serve      # http://localhost:8000/docs
"""
from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import Literal

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.api import generator as generators
from src.api import queries, retrieval
from src.config import database_url
from src.embeddings import Embedder, MiniLM

app = FastAPI(title="StreamGraph property graph")


def open_connection(url: str, **kwargs) -> Iterator[psycopg.Connection]:
    with psycopg.connect(url, connect_timeout=5, **kwargs) as conn:
        # One snapshot per request: the processor writes while we read, and a
        # response must not mix the graph before and after a sale.
        conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        conn.read_only = True
        yield conn


def connection() -> Iterator[psycopg.Connection]:
    yield from open_connection(database_url())


@app.exception_handler(psycopg.OperationalError)
def database_unavailable(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": "database unavailable"}, status_code=503)


def _found(result: dict | None, what: str) -> dict:
    if result is None:
        raise HTTPException(404, f"{what} not found")
    return result


@lru_cache(maxsize=1)
def _minilm() -> MiniLM:
    return MiniLM()


class _LazyMiniLM:
    """Loads the model on the first question that needs vector search."""

    def encode(self, texts):
        return _minilm().encode(texts)


def get_embedder() -> Embedder:
    return _LazyMiniLM()


def get_generator() -> generators.Generator:
    return generators.make_generator()


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@app.post("/ask")
def ask(
    body: Question,
    conn: psycopg.Connection = Depends(connection),
    embedder: Embedder = Depends(get_embedder),
    generator: generators.Generator = Depends(get_generator),
) -> dict:
    pack = retrieval.context_for(conn, embedder, body.question)
    result = generators.answer(generator, pack)
    return {
        "question": body.question,
        "answer": result.text,
        "citations": result.citations,
        "understood_as": pack["understood_as"],
        "mode": pack["mode"],
        "generator": result.generator,
        "stream_time": pack["stream_time"],
        "warnings": result.warnings,
    }


@app.get("/property/{property_id}/neighborhood")
def property_neighborhood(
    property_id: str,
    depth: int = Query(2, ge=1, le=queries.MAX_DEPTH),
    max_nodes: int = Query(queries.DEFAULT_MAX_NODES, ge=1, le=queries.MAX_NODES),
    conn: psycopg.Connection = Depends(connection),
) -> dict:
    return _found(queries.neighborhood(conn, property_id, depth, max_nodes), "property")


@app.get("/owner/{owner_id}/portfolio")
def owner_portfolio(owner_id: str, conn: psycopg.Connection = Depends(connection)) -> dict:
    return _found(queries.portfolio(conn, owner_id), "owner")


@app.get("/neighborhood/{neighborhood_id}/buyers")
def neighborhood_buyers(
    neighborhood_id: str,
    days: int = Query(180, ge=1, le=3650, description="window back from the newest event"),
    kind: Literal["person", "llc"] | None = None,
    limit: int = Query(10, ge=1, le=100),
    conn: psycopg.Connection = Depends(connection),
) -> dict:
    return _found(queries.buyers(conn, neighborhood_id, days, kind, limit), "neighborhood")
