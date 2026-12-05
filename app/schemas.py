"""Pydantic v2 request/response models."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Annotated, Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.services.taxonomy import CATEGORIES

T = TypeVar("T")

ProductStatus = Literal["published", "draft"]

# --------------------------------------------------------------------------
# Shared
# --------------------------------------------------------------------------


class Page(BaseModel, Generic[T]):
    """A page of results with the totals needed to render pagination."""

    items: list[T]
    total: int = Field(description="Total rows matching the filter, ignoring pagination.")
    limit: int
    offset: int


# --------------------------------------------------------------------------
# Supplier
# --------------------------------------------------------------------------


class SupplierBase(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=255)]
    city: Annotated[str | None, Field(default=None, max_length=120)]
    gst_no: Annotated[str | None, Field(default=None, max_length=20)]
    rating: Annotated[float | None, Field(default=None, ge=0, le=5)]
    verified: bool = False

    @field_validator("gst_no")
    @classmethod
    def _normalize_gst(cls, value: str | None) -> str | None:
        return value.strip().upper() if value else None


class SupplierCreate(SupplierBase):
    pass


class SupplierUpdate(BaseModel):
    """All fields optional - only what is supplied is written."""

    name: Annotated[str | None, Field(default=None, min_length=1, max_length=255)]
    city: Annotated[str | None, Field(default=None, max_length=120)]
    gst_no: Annotated[str | None, Field(default=None, max_length=20)]
    rating: Annotated[float | None, Field(default=None, ge=0, le=5)]
    verified: bool | None = None


class SupplierRead(SupplierBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime


# --------------------------------------------------------------------------
# Product
# --------------------------------------------------------------------------


class ProductBase(BaseModel):
    title: Annotated[str, Field(min_length=1, max_length=500)]
    category: Annotated[str, Field(min_length=1, max_length=120)]
    description: str | None = None
    specs: dict[str, Any] = Field(default_factory=dict)
    price: Annotated[Decimal | None, Field(default=None, ge=0)]
    moq: Annotated[int | None, Field(default=None, ge=1)]
    image_url: Annotated[str | None, Field(default=None, max_length=1000)]
    source_url: Annotated[str | None, Field(default=None, max_length=1000)]


class ProductCreate(ProductBase):
    supplier_id: int


class ProductUpdate(BaseModel):
    title: Annotated[str | None, Field(default=None, min_length=1, max_length=500)]
    category: Annotated[str | None, Field(default=None, min_length=1, max_length=120)]
    description: str | None = None
    specs: dict[str, Any] | None = None
    price: Annotated[Decimal | None, Field(default=None, ge=0)]
    moq: Annotated[int | None, Field(default=None, ge=1)]
    image_url: Annotated[str | None, Field(default=None, max_length=1000)]
    source_url: Annotated[str | None, Field(default=None, max_length=1000)]
    supplier_id: int | None = None


class ProductRead(ProductBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    supplier_id: int
    status: ProductStatus = "published"
    review_reasons: list[str] = Field(default_factory=list)
    extraction_confidence: float | None = None
    created_at: datetime


class ProductWithSupplier(ProductRead):
    supplier: SupplierRead


# --------------------------------------------------------------------------
# Vision extraction (structured output schema for the vision LLM)
# --------------------------------------------------------------------------


class ExtractedProduct(BaseModel):
    """Structured attributes a vision model must return for a listing image.

    This is the schema handed to the model as a structured-output contract, so
    field descriptions are part of the prompt - keep them instructive.
    """

    model_config = ConfigDict(extra="forbid")

    is_product_listing: bool = Field(
        description=(
            "True only if the image clearly shows a single product listing that can be "
            "catalogued. False for blurry, blank, unrelated, or multi-product images."
        )
    )
    unclear_reason: str | None = Field(
        default=None,
        description=(
            "When is_product_listing is false, a short buyer-facing explanation of why "
            "the image could not be catalogued. Null otherwise."
        ),
    )
    title: str = Field(
        default="",
        description=(
            "Concise B2B catalog title, e.g. 'Stainless Steel Centrifugal Pump 5 HP'. "
            "Empty string if the image is unusable."
        ),
    )
    category: str = Field(
        default="",
        description=(
            "Exactly one of the catalog categories: "
            + ", ".join(f"'{name}'" for name in CATEGORIES)
            + ". Use 'Other' if none fits; do not invent a category."
        ),
    )
    description: str = Field(
        default="",
        description="Two to four sentences describing the product for a B2B buyer.",
    )
    specs: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Flat map of technical attributes visible or confidently inferable from the "
            "image, e.g. {'material': 'Stainless Steel', 'power': '5 HP'}. Use snake_case "
            "keys and string values. Omit anything you cannot support from the image."
        ),
    )
    suggested_price: float | None = Field(
        default=None,
        description=(
            "Unit price in INR, only if a price is printed on the image. Null otherwise: "
            "never estimate a price."
        ),
    )
    moq: int | None = Field(
        default=None,
        description=(
            "Minimum order quantity as a whole number, only if printed on the image "
            "(e.g. 'MOQ: 50 pcs' -> 50). Null otherwise."
        ),
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Overall confidence in this extraction, 0.0 to 1.0.",
    )


class CategoryMapping(BaseModel):
    """How the extracted category was mapped onto the fixed taxonomy."""

    raw: str = Field(description="Category as the vision model returned it.")
    category: str | None = Field(description="Taxonomy category, or null if unmapped.")
    match: Literal["exact", "fuzzy", "synonym", "title"] | None


class ImageIngestResponse(BaseModel):
    """Result of ingesting a listing image into the catalog."""

    product: ProductWithSupplier
    extraction: ExtractedProduct
    status: ProductStatus = Field(
        description="published (indexed, searchable) or draft (held for review)."
    )
    review_reasons: list[str] = Field(description="Why a draft was held; empty if published.")
    category_mapping: CategoryMapping
    moq_source: Literal["form", "image", "specs"] | None = Field(
        description="Where the MOQ came from: the upload form, the image, or a spec line."
    )
    chunks_indexed: int = Field(description="0 for drafts: they are embedded on approval.")
    model: str = Field(description="Vision model that produced the extraction.")


class DraftApproval(BaseModel):
    """Optional reviewer corrections applied when a draft is approved."""

    model_config = ConfigDict(extra="forbid")

    title: Annotated[str | None, Field(default=None, min_length=1, max_length=500)]
    category: Annotated[
        str | None,
        Field(default=None, min_length=1, max_length=120, description="Mapped to the taxonomy."),
    ]
    description: str | None = None
    specs: dict[str, Any] | None = None
    price: Annotated[Decimal | None, Field(default=None, ge=0)]
    moq: Annotated[int | None, Field(default=None, ge=1)]


class DraftApproved(BaseModel):
    product: ProductWithSupplier
    chunks_indexed: int


# --------------------------------------------------------------------------
# Retrieval / citations
# --------------------------------------------------------------------------


class Citation(BaseModel):
    """Provenance for a retrieved chunk - enough to cite it in an answer."""

    product_id: int
    product_title: str
    category: str
    supplier_id: int
    supplier_name: str
    supplier_city: str | None
    supplier_verified: bool
    supplier_rating: float | None
    price: Decimal | None
    moq: int | None
    source_url: str | None
    image_url: str | None


SearchMode = Literal["hybrid", "vector", "keyword"]


class SearchHit(BaseModel):
    """The best-matching chunk of one product, with its citation attached.

    Results are product-level: each product appears at most once, represented by
    its highest-ranked chunk.
    """

    chunk_id: int
    section: str
    content: str
    score: float = Field(
        description=(
            "Reciprocal-rank-fusion score; higher is better. Only meaningful for "
            "ordering within one response, not as an absolute relevance measure."
        )
    )
    similarity: float | None = Field(
        description=(
            "Cosine similarity of this chunk to the query in [-1, 1]. Null when the "
            "chunk was found by keyword search only and has no comparable vector."
        )
    )
    distance: float | None = Field(
        description="Raw pgvector cosine distance (1 - similarity); lower is more similar."
    )
    keyword_score: float | None = Field(
        description="Postgres ts_rank of the chunk for the query; null if no keyword match."
    )
    vector_rank: int | None = Field(description="1-based rank in the vector list, if present.")
    keyword_rank: int | None = Field(description="1-based rank in the keyword list, if present.")
    citation: Citation


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    hits: list[SearchHit]


# --------------------------------------------------------------------------
# RAG answers (/ask)
# --------------------------------------------------------------------------


class AskFilters(BaseModel):
    """Structured filters applied to retrieval before the model sees anything."""

    model_config = ConfigDict(extra="forbid")

    category: str | None = None
    verified_only: bool = False
    min_price: Decimal | None = Field(default=None, ge=0)
    max_price: Decimal | None = Field(default=None, ge=0)
    city: str | None = Field(default=None, description="Supplier city, case-insensitive.")
    supplier_id: int | None = None


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=1000, description="The buyer's question.")
    filters: AskFilters | None = None
    top_k: int = Field(default=5, ge=1, le=10, description="Products to retrieve.")

    @field_validator("question")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class AskTimings(BaseModel):
    retrieval_ms: float
    generation_ms: float | None = Field(description="Null when the model was not called.")


class AskResponse(BaseModel):
    """A grounded answer: every citation refers to a product in ``retrieved``."""

    answer: str
    grounded: bool = Field(
        description=(
            "True when the answer is supported by at least one cited catalog product; "
            "false for the 'not found in the catalog' answer."
        )
    )
    citations: list[Citation] = Field(
        description="Products cited in the answer, in order of first citation."
    )
    retrieved: list[SearchHit] = Field(
        description=(
            "The products given to the model as sources (hits above the relevance "
            "threshold). Every citation is one of these."
        )
    )
    rejected_citations: list[int] = Field(
        description="Ids the model cited that were not among the sources; removed from the answer."
    )
    relevance_threshold: float = Field(
        description="Minimum cosine similarity for a hit to be used as a source."
    )
    model: str | None = Field(description="provider:model that wrote the answer, if called.")
    timings: AskTimings


# --------------------------------------------------------------------------
# Agent (/agent/chat)
# --------------------------------------------------------------------------

ThreadId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_.:-]+$",
        description="Conversation id; reuse it to continue a conversation.",
    ),
]


class AgentChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thread_id: ThreadId
    message: str = Field(min_length=1, max_length=2000)
    filters: AskFilters | None = Field(
        default=None, description="Hard constraints every tool call must respect."
    )

    @field_validator("message")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


class AgentFailure(BaseModel):
    claim: str
    cited: list[int]
    reason: str


class AgentStep(BaseModel):
    """One thing the agent did this turn, in order."""

    type: Literal["tool", "validation", "retry"]
    tool: str | None = None
    label: str | None = None
    args: dict[str, Any] | None = None
    summary: str | None = None
    product_ids: list[int] = Field(default_factory=list)
    ok: bool | None = None
    verdict: str | None = None
    failures: list[AgentFailure] = Field(default_factory=list)
    attempt: int | None = None
    strategy: str | None = None
    reason: str | None = None


class ToolStartEvent(BaseModel):
    """SSE ``tool_start``: a tool call began (``label`` is UI text)."""

    type: Literal["tool_start"]
    tool: str
    label: str
    args: dict[str, Any]


class ToolEndEvent(BaseModel):
    """SSE ``tool_end``: a tool call finished; ``product_ids`` it surfaced."""

    type: Literal["tool_end"]
    tool: str
    label: str
    args: dict[str, Any]
    summary: str
    product_ids: list[int]


class ValidationEvent(BaseModel):
    """SSE ``validation``: claim checks on the draft (verdict ok/retry/give_up/not_found)."""

    type: Literal["validation"]
    ok: bool
    verdict: str
    failures: list[AgentFailure]
    attempt: int


class RetryEvent(BaseModel):
    """SSE ``retry``: a new attempt starts; discard the streamed draft."""

    type: Literal["retry"]
    attempt: int
    strategy: Literal["correct_answer", "relaxed_search"]
    reason: str
    product_ids: list[int] = Field(default_factory=list)


class TokenEvent(BaseModel):
    """SSE ``token``: draft answer text (unvalidated until ``final``)."""

    text: str


class StreamErrorEvent(BaseModel):
    """SSE ``error``: the turn failed; ``status`` is the HTTP status it maps to."""

    status: int
    detail: str


class AgentChatResponse(BaseModel):
    thread_id: str
    answer: str
    grounded: bool
    citations: list[Citation] = Field(description="Products cited in the answer, in order.")
    retrieved: list[Citation] = Field(description="Products the agent looked at this turn.")
    steps: list[AgentStep]
    attempts: int = Field(description="Validation retries used this turn.")
    llm_calls: int = Field(description="Chat-model calls made this turn.")
    dropped_claims: list[str] = Field(
        description="Unsupported sentences removed after the retry budget ran out."
    )
    model: str
    elapsed_ms: float


class ThreadMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ThreadHistory(BaseModel):
    thread_id: str
    messages: list[ThreadMessage]


class AgentStreamEvents(BaseModel):
    """Documentation-only: the payload of each SSE event, keyed by the ``event:`` name.

    ``POST /agent/chat/stream`` sends one ``event: <name>`` / ``data: <json>`` frame
    per event; exactly one ``final`` (an :class:`AgentChatResponse`) or ``error``
    ends the stream.
    """

    tool_start: ToolStartEvent
    tool_end: ToolEndEvent
    validation: ValidationEvent
    retry: RetryEvent
    token: TokenEvent
    final: AgentChatResponse
    error: StreamErrorEvent
