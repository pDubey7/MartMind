"""The LangGraph catalog agent: chat, streaming chat and thread history."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, status
from fastapi.responses import StreamingResponse

from app.agent.service import (
    AgentGraph,
    get_agent_graph,
    run_turn,
    stream_turn,
    thread_history,
)
from app.deps import ChatModelFactory, CurrentEmbedder, DbSession
from app.schemas import AgentChatRequest, AgentChatResponse, AgentStreamEvents, ThreadHistory
from app.services.llm import llm_errors


class EventStreamResponse(StreamingResponse):
    """Server-Sent Events; documented in OpenAPI as ``text/event-stream``."""

    media_type = "text/event-stream"


router = APIRouter(prefix="/agent", tags=["agent"])

Graph = Annotated[AgentGraph, Depends(get_agent_graph)]

_ERRORS: dict[int | str, dict[str, str]] = {
    429: {"description": "Embedding or language model quota exhausted"},
    502: {"description": "Upstream model failure"},
    503: {"description": "Embedding or language model not configured / key rejected"},
}


@router.post(
    "/chat",
    response_model=AgentChatResponse,
    summary="Ask the catalog agent (multi-step tool calling, validated citations)",
    responses=_ERRORS,
)
def chat(
    request: AgentChatRequest,
    db: DbSession,
    embedder: CurrentEmbedder,
    chat_model_factory: ChatModelFactory,
    graph: Graph,
) -> AgentChatResponse:
    """One conversational turn. The agent plans tool calls (`search_catalog`,
    `get_product`, `get_supplier`, `compare_products`), drafts an answer with
    `[product_id]` citations, and a validator checks every sentence against the
    sources it cites; failures trigger up to `AGENT_MAX_RETRIES` corrections.

    Reuse `thread_id` to continue a conversation (memory is checkpointed in
    Postgres). `steps` lists what the agent did; `llm_calls` what it cost.
    """
    return run_turn(
        graph, request, db=db, embedder=embedder, chat_model_factory=chat_model_factory
    )


@router.post(
    "/chat/stream",
    summary="Streaming agent turn (Server-Sent Events)",
    response_class=EventStreamResponse,
    responses={
        200: {
            "description": (
                "text/event-stream of `tool_start`, `tool_end`, `validation`, `retry`, "
                "`token` and a final `final` (or `error`) event."
            ),
            "model": AgentStreamEvents,
        },
        **_ERRORS,
    },
)
def chat_stream(
    request: AgentChatRequest,
    embedder: CurrentEmbedder,
    chat_model_factory: ChatModelFactory,
    graph: Graph,
) -> EventStreamResponse:
    """Same turn as `POST /agent/chat`, streamed. `token` events are draft text;
    after a `retry` event the draft restarts, and `final` carries the validated
    answer."""
    with llm_errors():
        chat_model = chat_model_factory()  # fail with a real status before streaming
    return EventStreamResponse(
        stream_turn(graph, request, embedder=embedder, chat_model=chat_model),
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get(
    "/threads/{thread_id}",
    response_model=ThreadHistory,
    summary="A conversation's messages and final answers",
)
def get_thread(
    graph: Graph,
    thread_id: Annotated[str, Path(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")],
) -> ThreadHistory:
    history = thread_history(graph, thread_id)
    if history is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No conversation {thread_id!r}.")
    return history
