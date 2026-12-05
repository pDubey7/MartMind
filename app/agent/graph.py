"""The MartMind agent: a LangGraph ``StateGraph`` over the catalog tools.

::

    START -> start -> agent --tool calls--> tools -> agent
                        |
                        +--text--> answer -> validate --ok / not found--> finalize -> END
                                               |
                                               +--fail, retries left--> rewrite -> agent
                                               |                  (nothing found -> finalize)
                                               +--fail, retries spent--> finalize

LLM budget: ``agent`` is the only node that calls the model, once per visit.
Independent tool calls run in parallel within one round, rounds are capped at
``AGENT_MAX_TOOL_STEPS`` (at the cap tools stay declared but disabled, so the
model must answer), and validation retries are capped at ``AGENT_MAX_RETRIES``.
A typical question costs 2 calls (search, answer); a comparison 3.

* ``answer`` strips citations of ids that were never retrieved (shared with /ask).
* ``validate`` checks every sentence against the sources it cites
  (:mod:`app.agent.support`) -- numbers must appear in the cited source, the claim
  must be about the cited product, and factual numbers need a citation.
* ``rewrite`` either sends the failures back to the model, which rewrites its
  query or answer, or -- when nothing relevant was retrieved -- re-runs retrieval
  for the buyer's original question with the model's own filters dropped (no LLM
  call). If that finds nothing too, the answer is an honest "not found".
* ``finalize`` returns the validated answer; after the last retry it drops the
  unsupported sentences, and if nothing grounded remains it answers "not found".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Final, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from app.agent.support import (
    SupportFailure,
    check_support,
    cited_ids,
    describe,
    drop_unsupported,
)
from app.agent.tools import TOOL_SPECS, AgentContext, bindable_tools, run_tool
from app.services.llm import llm_errors, message_text, no_tool_choice
from app.services.rag import (
    CITATION_RULE,
    GROUNDING_RULE,
    NOT_FOUND_ANSWER,
    NOT_FOUND_RULE,
    NOT_FOUND_SENTINEL,
    NUMBERS_RULE,
    STYLE_RULE,
    UNTRUSTED_RULE,
    retrieve_sources,
    validate_citations,
)

#: Marks messages in ``additional_kwargs["martmind"]``.
FEEDBACK: Final = "feedback"
FINAL: Final = "final"

Verdict = Literal["ok", "retry", "give_up", "not_found"]
RetryReason = Literal["unsupported", "no_hits"]


def merge_retrieved(
    left: dict[str, dict[str, Any]] | None, right: dict[str, dict[str, Any]] | None
) -> dict[str, dict[str, Any]]:
    """Reducer: products retrieved so far in the thread, keyed by str(product_id)."""
    return {**(left or {}), **(right or {})}


class AgentState(TypedDict, total=False):
    """Checkpointed graph state. Everything here is JSON-friendly."""

    messages: Annotated[list[AnyMessage], add_messages]
    #: The buyer's message for the current turn.
    query: str
    #: Hard filters from the API request (JSON form of SearchFilters).
    filters: dict[str, Any] | None
    #: Every product shown to the model in this thread:
    #: str(id) -> {"source": rendered block, "citation": Citation as JSON}.
    retrieved: Annotated[dict[str, dict[str, Any]], merge_retrieved]
    #: Product ids retrieved during the current turn, in order.
    turn_ids: list[int]
    draft_answer: str
    citations: list[int]
    attempts: int
    tool_steps: int
    llm_calls: int
    #: Index in ``messages`` where the current turn starts.
    turn_start: int
    verdict: Verdict | None
    retry_reason: RetryReason | None
    validation: dict[str, Any] | None
    #: Step log for the current turn (tool calls, validations, retries).
    steps: list[dict[str, Any]]
    final: dict[str, Any] | None


@dataclass(slots=True)
class AgentRuntime:
    """Per-invocation context: never checkpointed."""

    tools: AgentContext
    model: BaseChatModel


AGENT_PROMPT_TEMPLATE: Final = """\
You are MartMind, a sourcing assistant for an Indian B2B marketplace. You help \
buyers find products and suppliers in the catalog using your tools.

How to work:
- Always use tools to look products up; never answer catalog questions from memory.
- Use search_catalog with filters when the buyer states a category, price range, \
city or verified suppliers. Use compare_products to compare specific products, \
get_product / get_supplier for details.
- Make independent tool calls together in one step (for example two searches for \
two different products). You have at most {max_steps} tool steps per question, so \
plan them.
- If a search finds nothing relevant, try at most one reworded search; if that \
also fails, the catalog does not have it.
- Product ids appear in each <source id="..."> block and in earlier answers of this \
conversation.

Writing the answer:
1. {citation}
2. {grounding}
3. {numbers}
4. {not_found}
5. {untrusted}
6. {style}"""


def agent_system_prompt(max_steps: int) -> str:
    return AGENT_PROMPT_TEMPLATE.format(
        max_steps=max_steps,
        citation=CITATION_RULE,
        grounding=GROUNDING_RULE,
        numbers=NUMBERS_RULE,
        not_found=NOT_FOUND_RULE,
        untrusted=UNTRUSTED_RULE,
        style=STYLE_RULE,
    )


def _emit(event: dict[str, Any]) -> None:
    get_stream_writer()(event)


def answered_turns(messages: list[AnyMessage]) -> list[tuple[str, str]]:
    """(question, final answer) pairs, skipping turns that never finished.

    A turn that failed mid-way (e.g. a 429) leaves its question in the checkpoint
    with no final answer; it is dropped rather than shown to the model unanswered.
    """
    pairs: list[tuple[str, str]] = []
    question: str | None = None
    for message in messages:
        tag = message.additional_kwargs.get("martmind")
        if isinstance(message, HumanMessage) and tag != FEEDBACK:
            question = str(message.content)
        elif isinstance(message, AIMessage) and tag == FINAL and question is not None:
            pairs.append((question, str(message.content)))
            question = None
    return pairs


def _history(messages: list[AnyMessage], turn_start: int, limit: int) -> list[BaseMessage]:
    """Earlier turns condensed to buyer questions and final answers."""
    condensed: list[BaseMessage] = []
    for question, final_answer in answered_turns(messages[:turn_start]):
        condensed += [HumanMessage(content=question), AIMessage(content=final_answer)]
    return condensed[-limit:] if limit > 0 else []


# --- Nodes ---------------------------------------------------------------------------


def start(state: AgentState) -> dict[str, Any]:
    """Reset per-turn fields; remember where this turn's messages begin."""
    return {
        "turn_start": len(state.get("messages", [])) - 1,
        "turn_ids": [],
        "draft_answer": "",
        "citations": [],
        "attempts": 0,
        "tool_steps": 0,
        "llm_calls": 0,
        "verdict": None,
        "retry_reason": None,
        "validation": None,
        "steps": [],
        "final": None,
    }


def agent(state: AgentState, runtime: Runtime[AgentRuntime]) -> dict[str, Any]:
    ctx = runtime.context
    settings = ctx.tools.settings
    messages = state["messages"]
    turn_start = state.get("turn_start", 0)
    prompt: list[BaseMessage] = [
        SystemMessage(content=agent_system_prompt(settings.agent_max_tool_steps)),
        *_history(messages, turn_start, settings.agent_history_messages),
        *messages[turn_start:],
    ]
    budget_left = state.get("tool_steps", 0) < settings.agent_max_tool_steps
    options: dict[str, Any] = {} if budget_left else {"tool_choice": no_tool_choice(settings)}
    model = ctx.model.bind_tools(bindable_tools(), **options)
    with llm_errors():
        reply = model.invoke(prompt)
    if not budget_left and isinstance(reply, AIMessage) and reply.tool_calls:
        # Defensive: a provider ignoring tool_choice must not leave dangling calls.
        reply = AIMessage(content=reply.content)
    return {"messages": [reply], "llm_calls": state.get("llm_calls", 0) + 1}


def route_after_agent(state: AgentState) -> Literal["tools", "answer"]:
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "answer"


def tools(state: AgentState, runtime: Runtime[AgentRuntime]) -> dict[str, Any]:
    """Execute every tool call of the last model message (one tool step)."""
    last = state["messages"][-1]
    assert isinstance(last, AIMessage)
    turn_ids = list(state.get("turn_ids", []))
    steps = list(state.get("steps", []))
    retrieved: dict[str, dict[str, Any]] = {}
    replies: list[ToolMessage] = []
    for call in last.tool_calls:
        name = call["name"]
        spec = TOOL_SPECS.get(name)
        label = spec.label if spec else name
        _emit({"type": "tool_start", "tool": name, "label": label, "args": call["args"]})
        result = run_tool(runtime.context.tools, name, call["args"])
        new_ids = list(result.sources)
        for product_id in new_ids:
            retrieved[str(product_id)] = {
                "source": result.sources[product_id],
                "citation": result.citations[product_id].model_dump(mode="json"),
            }
            if product_id not in turn_ids:
                turn_ids.append(product_id)
        step = {
            "type": "tool", "tool": name, "label": label, "args": call["args"],
            "summary": result.summary, "product_ids": new_ids,
        }
        steps.append(step)
        _emit({**step, "type": "tool_end"})
        replies.append(
            ToolMessage(content=result.text, tool_call_id=call["id"] or name, name=name)
        )
    return {
        "messages": replies,
        "retrieved": retrieved,
        "turn_ids": turn_ids,
        "steps": steps,
        "tool_steps": state.get("tool_steps", 0) + 1,
    }


def answer(state: AgentState) -> dict[str, Any]:
    """Take the model's draft and strip citations of never-retrieved products."""
    draft = message_text(state["messages"][-1])
    if draft.upper().startswith(NOT_FOUND_SENTINEL):
        return {"draft_answer": NOT_FOUND_SENTINEL, "citations": [],
                "validation": {"rejected": []}}
    allowed = {int(key) for key in state.get("retrieved", {})}
    check = validate_citations(draft, allowed)
    return {
        "draft_answer": check.text,
        "citations": check.cited,
        "validation": {"rejected": check.rejected},
    }


def _sources(state: AgentState) -> dict[int, str]:
    return {int(key): value["source"] for key, value in state.get("retrieved", {}).items()}


def validate(state: AgentState, runtime: Runtime[AgentRuntime]) -> dict[str, Any]:
    settings = runtime.context.tools.settings
    draft = state.get("draft_answer", "")
    attempts = state.get("attempts", 0)
    can_retry = attempts < settings.agent_max_retries
    rejected = list((state.get("validation") or {}).get("rejected", []))
    failures: list[dict[str, Any]] = []
    reason: RetryReason | None = None

    if draft == NOT_FOUND_SENTINEL or not state.get("citations"):
        if not state.get("turn_ids") and not state.get("retry_reason") == "no_hits":
            verdict: Verdict = "retry" if can_retry else "not_found"
            reason = "no_hits"
        elif draft == NOT_FOUND_SENTINEL:
            verdict = "not_found"
        else:
            failures.append({"claim": draft[:200], "cited": [],
                             "reason": "the answer cites no sources"})
            verdict, reason = ("retry", "unsupported") if can_retry else ("not_found", None)
    else:
        report = check_support(draft, _sources(state), question=state.get("query", ""))
        failures = [
            {"claim": f.claim, "cited": f.cited, "reason": f.reason} for f in report.failures
        ]
        failures += [
            {"claim": "", "cited": [product_id], "reason": f"cited {product_id}, never retrieved"}
            for product_id in rejected
        ]
        if not failures:
            verdict = "ok"
        elif can_retry:
            verdict, reason = "retry", "unsupported"
        else:
            verdict = "give_up"

    event = {"type": "validation", "ok": verdict == "ok", "verdict": verdict,
             "failures": failures, "attempt": attempts}
    _emit(event)
    return {
        "verdict": verdict,
        "retry_reason": reason or state.get("retry_reason"),
        "validation": {"rejected": rejected, "failures": failures},
        "steps": [*state.get("steps", []), event],
    }


def route_after_validate(state: AgentState) -> Literal["rewrite", "finalize"]:
    return "rewrite" if state.get("verdict") == "retry" else "finalize"


def rewrite(state: AgentState, runtime: Runtime[AgentRuntime]) -> dict[str, Any]:
    """Prepare the next attempt: correction feedback, or a relaxed re-retrieval."""
    ctx = runtime.context.tools
    attempt = state.get("attempts", 0) + 1
    steps = list(state.get("steps", []))
    if state.get("retry_reason") != "no_hits":
        failures = (state.get("validation") or {}).get("failures", [])
        feedback = (
            "Your draft failed validation against the catalog sources:\n"
            + describe(_as_failures(failures))
            + "\n\nRewrite the answer so every sentence is supported by the source it "
            "cites: correct or remove each listed sentence, quote numbers exactly as the "
            "source states them, and cite the product that states each fact. If the "
            "sources lack what the buyer asked, search again with reworded queries, or "
            "say the detail is not listed."
        )
        step = {"type": "retry", "attempt": attempt, "strategy": "correct_answer",
                "reason": f"{len(failures)} unsupported claim(s)"}
        _emit(step)
        return {
            "attempts": attempt,
            "messages": [HumanMessage(content=feedback, additional_kwargs={"martmind": FEEDBACK})],
            "steps": [*steps, step],
            "verdict": None,
        }

    # Nothing relevant was retrieved: retry retrieval for the buyer's own words,
    # without the model's filters (the request's hard filters still apply).
    _emit({"type": "tool_start", "tool": "search_catalog", "label": "Broadening search…",
           "args": {"query": state.get("query", "")}})
    found = retrieve_sources(
        ctx.db, state.get("query", ""), embedder=ctx.embedder, filters=ctx.hard_filters,
        top_k=ctx.settings.agent_top_k, settings=ctx.settings,
    )
    _emit({"type": "tool_end", "tool": "search_catalog", "label": "Broadening search…",
           "args": {"query": state.get("query", "")},
           "summary": f"{len(found.sources)} products", "product_ids": list(found.sources)})
    step = {"type": "retry", "attempt": attempt, "strategy": "relaxed_search",
            "reason": "no relevant products retrieved", "product_ids": list(found.sources)}
    _emit(step)
    if not found.sources:
        return {"attempts": attempt, "verdict": "not_found", "steps": [*steps, step]}
    feedback = (
        "A broader catalog search for the buyer's original question found these "
        "products. Answer from them if they fit the question, otherwise reply "
        f"{NOT_FOUND_SENTINEL}.\n" + "\n".join(found.sources.values())
    )
    return {
        "attempts": attempt,
        "messages": [HumanMessage(content=feedback, additional_kwargs={"martmind": FEEDBACK})],
        "retrieved": {
            str(pid): {"source": found.sources[pid],
                       "citation": found.citations[pid].model_dump(mode="json")}
            for pid in found.sources
        },
        "turn_ids": [*state.get("turn_ids", []), *found.sources],
        "steps": [*steps, step],
        "verdict": None,
    }


def _as_failures(raw: list[dict[str, Any]]) -> list[SupportFailure]:
    return [SupportFailure(f["claim"], list(f["cited"]), f["reason"]) for f in raw]


def route_after_rewrite(state: AgentState) -> Literal["agent", "finalize"]:
    return "finalize" if state.get("verdict") == "not_found" else "agent"


def finalize(state: AgentState) -> dict[str, Any]:
    verdict = state.get("verdict")
    draft = state.get("draft_answer", "")
    dropped: list[str] = []
    answer_text, grounded = NOT_FOUND_ANSWER, False

    if verdict == "ok":
        answer_text, grounded = draft, True
    elif verdict == "give_up":
        report = check_support(draft, _sources(state), question=state.get("query", ""))
        dropped = sorted(report.unsupported_claims)
        kept = drop_unsupported(draft, report)
        if cited_ids(kept):
            answer_text, grounded = kept, True

    citations = cited_ids(answer_text) if grounded else []
    final = {"answer": answer_text, "grounded": grounded, "citations": citations,
             "dropped_claims": dropped, "verdict": verdict}
    return {
        "final": final,
        "citations": citations,
        "messages": [AIMessage(content=answer_text, additional_kwargs={"martmind": FINAL})],
    }


def build_agent_graph(
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[AgentState, AgentRuntime, AgentState, AgentState]:
    graph = StateGraph(AgentState, context_schema=AgentRuntime)
    graph.add_node("start", start)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_node("answer", answer)
    graph.add_node("validate", validate)
    graph.add_node("rewrite", rewrite)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "start")
    graph.add_edge("start", "agent")
    graph.add_conditional_edges("agent", route_after_agent, ["tools", "answer"])
    graph.add_edge("tools", "agent")
    graph.add_edge("answer", "validate")
    graph.add_conditional_edges("validate", route_after_validate, ["rewrite", "finalize"])
    graph.add_conditional_edges("rewrite", route_after_rewrite, ["agent", "finalize"])
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)
