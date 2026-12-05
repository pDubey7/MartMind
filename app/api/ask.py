"""Grounded, citation-validated answers over the catalog."""

from __future__ import annotations

from fastapi import APIRouter

from app.deps import ChatModelFactory, CurrentEmbedder, DbSession
from app.schemas import AskRequest, AskResponse
from app.services.rag import answer_question

router = APIRouter(tags=["ask"])


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Answer a buyer question from the catalog, with citations",
    responses={
        429: {"description": "Embedding or language model quota exhausted"},
        502: {"description": "Upstream model failure"},
        503: {"description": "Embedding or language model not configured / key rejected"},
    },
)
def ask(
    request: AskRequest,
    db: DbSession,
    embedder: CurrentEmbedder,
    chat_model_factory: ChatModelFactory,
) -> AskResponse:
    """Retrieve relevant products (hybrid search), then have the LLM answer **only**
    from them, citing each claim inline as `[product_id]`.

    Every citation in the returned answer is guaranteed to be one of `retrieved`;
    ids the model invents are stripped and listed in `rejected_citations`. When no
    product clears the relevance threshold, or the model finds no answer in the
    sources, the response says so (`grounded: false`) instead of guessing.
    """
    return answer_question(
        db,
        request.question,
        embedder=embedder,
        chat_model_factory=chat_model_factory,
        filters=request.filters,
        top_k=request.top_k,
    )
