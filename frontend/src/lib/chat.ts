import { ApiError, type AgentChatResponse } from "../api/client";
import type { Step } from "../components/StepTimeline";
import { fromCitation, type CardProduct } from "./cards";
import type { AgentEvent } from "./sse";

export type Meta = Pick<AgentChatResponse, "llm_calls" | "attempts" | "elapsed_ms" | "model" | "grounded" | "dropped_claims">;

export type ChatMessage =
  | { role: "user"; text: string }
  | {
      role: "assistant";
      text: string;
      /** null: from history, cards are looked up by the cited ids. */
      cards: CardProduct[] | null;
      steps: Step[];
      pending: boolean;
      draft: string;
      meta?: Meta;
      error?: unknown;
    };

export type AssistantMessage = Extract<ChatMessage, { role: "assistant" }>;

/** Apply one stream event to the in-progress assistant message. */
export function applyEvent(message: AssistantMessage, event: AgentEvent): AssistantMessage {
  switch (event.event) {
    case "tool_start":
      return {
        ...message,
        steps: [
          ...message.steps,
          { kind: "tool", tool: event.data.tool, label: event.data.label, args: event.data.args, running: true },
        ],
      };
    case "tool_end": {
      const steps = [...message.steps];
      for (let i = steps.length - 1; i >= 0; i--) {
        const step = steps[i]!;
        if (step.kind === "tool" && step.running && step.tool === event.data.tool) {
          steps[i] = { ...step, running: false, summary: event.data.summary };
          break;
        }
      }
      return { ...message, steps };
    }
    case "validation":
      return {
        ...message,
        steps: [...message.steps, { kind: "validation", verdict: event.data.verdict, failures: event.data.failures }],
      };
    case "retry":
      return {
        ...message,
        draft: "",
        steps: [
          ...message.steps,
          { kind: "retry", attempt: event.data.attempt, strategy: event.data.strategy, reason: event.data.reason },
        ],
      };
    case "token":
      return { ...message, draft: message.draft + event.data.text };
    case "final": {
      const final = event.data;
      return {
        ...message,
        pending: false,
        draft: "",
        text: final.answer,
        cards: final.citations.map(fromCitation),
        meta: {
          llm_calls: final.llm_calls,
          attempts: final.attempts,
          elapsed_ms: final.elapsed_ms,
          model: final.model,
          grounded: final.grounded,
          dropped_claims: final.dropped_claims,
        },
      };
    }
    case "error":
      return { ...message, pending: false, error: new ApiError(event.data.status, event.data.detail) };
  }
}

