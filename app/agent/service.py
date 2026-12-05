"""Running the agent graph: checkpointer, one turn, SSE streaming, thread history."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph.state import CompiledStateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy.orm import Session

from app.agent.graph import AgentRuntime, AgentState, answered_turns, build_agent_graph
from app.agent.tools import AgentContext
from app.config import Settings, get_settings
from app.db import SessionLocal
from app.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    AgentStep,
    Citation,
    ThreadHistory,
    ThreadMessage,
)
from app.services.embeddings import Embedder, EmbeddingConfigError, EmbeddingError
from app.services.embeddings import EmbeddingRateLimitError as _EmbeddingRateLimit
from app.services.llm import LLMError, chat_model_name, llm_errors
from app.services.retrieval import SearchFilters

AgentGraph = CompiledStateGraph[AgentState, AgentRuntime, AgentState, AgentState]

#: Generous bound on graph steps; the tool and retry budgets bind long before it.
RECURSION_LIMIT = 40

_lock = threading.Lock()
_graph: AgentGraph | None = None
_pool: ConnectionPool[Any] | None = None


def postgres_conninfo(settings: Settings) -> str:
    """The SQLAlchemy URL as a plain libpq URL for psycopg."""
    return settings.sync_database_url.replace("postgresql+psycopg://", "postgresql://", 1)


def _build_checkpointer(settings: Settings) -> BaseCheckpointSaver[Any]:
    global _pool
    if settings.agent_checkpointer == "memory":
        return InMemorySaver()
    _pool = ConnectionPool(
        conninfo=postgres_conninfo(settings),
        max_size=10,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    saver = PostgresSaver(_pool)
    saver.setup()  # idempotent: creates/migrates the checkpoint tables
    return saver


def get_agent_graph() -> AgentGraph:
    """The process-wide compiled graph (FastAPI dependency; tests override it)."""
    global _graph
    with _lock:
        if _graph is None:
            _graph = build_agent_graph(_build_checkpointer(get_settings()))
        return _graph


def close_agent_resources() -> None:
    global _graph, _pool
    with _lock:
        if _pool is not None:
            _pool.close()
        _graph, _pool = None, None


def _config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}


def _hard_filters(request: AgentChatRequest) -> SearchFilters:
    return SearchFilters(**request.filters.model_dump()) if request.filters else SearchFilters()


def _inputs(request: AgentChatRequest) -> AgentState:
    return {
        "messages": [HumanMessage(content=request.message)],
        "query": request.message,
        "filters": request.filters.model_dump(mode="json") if request.filters else None,
    }


def build_response(
    state: dict[str, Any], *, thread_id: str, model: str, elapsed_ms: float
) -> AgentChatResponse:
    final = state.get("final") or {}
    retrieved: dict[str, dict[str, Any]] = state.get("retrieved", {})

    def citation(product_id: int) -> Citation | None:
        entry = retrieved.get(str(product_id))
        return Citation.model_validate(entry["citation"]) if entry else None

    cited = [c for c in map(citation, final.get("citations", [])) if c is not None]
    looked_at = [c for c in map(citation, state.get("turn_ids", [])) if c is not None]
    return AgentChatResponse(
        thread_id=thread_id,
        answer=final.get("answer", ""),
        grounded=bool(final.get("grounded")),
        citations=cited,
        retrieved=looked_at,
        steps=[AgentStep.model_validate(step) for step in state.get("steps", [])],
        attempts=state.get("attempts", 0),
        llm_calls=state.get("llm_calls", 0),
        dropped_claims=final.get("dropped_claims", []),
        model=model,
        elapsed_ms=elapsed_ms,
    )


def _runtime(
    request: AgentChatRequest,
    *,
    db: Session,
    embedder: Embedder,
    chat_model: BaseChatModel,
    settings: Settings,
) -> AgentRuntime:
    return AgentRuntime(
        tools=AgentContext(
            db=db, embedder=embedder, settings=settings, hard_filters=_hard_filters(request)
        ),
        model=chat_model,
    )


def run_turn(
    graph: AgentGraph,
    request: AgentChatRequest,
    *,
    db: Session,
    embedder: Embedder,
    chat_model_factory: Callable[[], BaseChatModel],
    settings: Settings | None = None,
) -> AgentChatResponse:
    """Run one conversational turn to completion."""
    cfg = settings or get_settings()
    started = time.perf_counter()
    with llm_errors():
        chat_model = chat_model_factory()
    runtime = _runtime(request, db=db, embedder=embedder, chat_model=chat_model, settings=cfg)
    state = graph.invoke(_inputs(request), _config(request.thread_id), context=runtime)
    return build_response(
        state, thread_id=request.thread_id, model=chat_model_name(cfg),
        elapsed_ms=(time.perf_counter() - started) * 1000,
    )


def sse(event: str, data: Any) -> str:
    """One Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _error_status(exc: Exception) -> int:
    if isinstance(exc, LLMError):
        return exc.status_code
    if isinstance(exc, EmbeddingConfigError):
        return 503
    if isinstance(exc, _EmbeddingRateLimit):
        return 429
    return 502


def stream_turn(
    graph: AgentGraph,
    request: AgentChatRequest,
    *,
    embedder: Embedder,
    chat_model: BaseChatModel,
    settings: Settings | None = None,
    session_factory: Callable[[], Session] = SessionLocal,
) -> Iterator[str]:
    """Run one turn, yielding SSE frames as it goes.

    Events: ``tool_start`` / ``tool_end`` (each tool call, with a UI label),
    ``validation`` (claim checks), ``retry`` (a new attempt starts: discard the
    streamed draft), ``token`` (model text as it is generated -- a *draft* until
    validated), then exactly one ``final`` (the validated response, same shape as
    ``POST /agent/chat``) or ``error``.
    """
    cfg = settings or get_settings()
    started = time.perf_counter()
    config = _config(request.thread_id)
    # Own session: the request-scoped one may close before the stream finishes.
    with session_factory() as db:
        runtime = _runtime(request, db=db, embedder=embedder, chat_model=chat_model, settings=cfg)
        try:
            for part in graph.stream(
                _inputs(request), config, context=runtime, stream_mode=["custom", "messages"]
            ):
                # With a list of modes, each part is a (mode, payload) pair.
                mode, chunk = cast(tuple[str, Any], part)
                if mode == "custom":
                    yield sse(str(chunk.get("type", "step")), chunk)
                    continue
                message, metadata = chunk
                if metadata.get("langgraph_node") == "agent" and isinstance(
                    message, AIMessageChunk
                ):
                    text = message.text
                    if text:
                        yield sse("token", {"text": text})
            state = graph.get_state(config).values
            response = build_response(
                state, thread_id=request.thread_id, model=chat_model_name(cfg),
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )
            yield sse("final", response.model_dump(mode="json"))
        except (LLMError, EmbeddingError) as exc:
            yield sse("error", {"status": _error_status(exc), "detail": str(exc)})


def thread_history(graph: AgentGraph, thread_id: str) -> ThreadHistory | None:
    """The conversation as the buyer saw it: their messages and final answers."""
    snapshot = graph.get_state(_config(thread_id))
    messages = snapshot.values.get("messages") if snapshot.values else None
    if not messages:
        return None
    turns: list[ThreadMessage] = []
    for question, final_answer in answered_turns(messages):
        turns += [
            ThreadMessage(role="user", content=question),
            ThreadMessage(role="assistant", content=final_answer),
        ]
    return ThreadHistory(thread_id=thread_id, messages=turns)
