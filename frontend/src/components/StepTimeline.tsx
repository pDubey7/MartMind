import { Spinner } from "./ui";

export type Step =
  | { kind: "tool"; tool: string; label: string; args: Record<string, unknown>; running: boolean; summary?: string }
  | { kind: "validation"; verdict: string; failures: { claim: string; reason: string }[] }
  | { kind: "retry"; attempt: number; strategy: string; reason: string };

function describeArgs(args: Record<string, unknown>): string {
  if (typeof args.query === "string") return `“${args.query}”`;
  if (Array.isArray(args.product_ids)) return `products ${args.product_ids.join(", ")}`;
  if (typeof args.product_id === "number") return `product ${args.product_id}`;
  if (typeof args.supplier_id === "number") return `supplier ${args.supplier_id}`;
  return "";
}

const VERDICTS: Record<string, { icon: string; text: string; tone: string }> = {
  ok: { icon: "✓", text: "Answer checked against the cited products", tone: "text-emerald-700" },
  retry: { icon: "⚠", text: "Some claims weren't supported by their sources", tone: "text-amber-700" },
  give_up: { icon: "⚠", text: "Unsupported sentences were removed", tone: "text-amber-700" },
  not_found: { icon: "∅", text: "No matching products in the catalog", tone: "text-slate-600" },
};

export function StepTimeline({ steps }: { steps: Step[] }) {
  if (!steps.length) return null;
  return (
    <ol aria-label="Agent steps" className="space-y-1 border-l-2 border-slate-200 pl-3 text-xs">
      {steps.map((step, index) => {
        if (step.kind === "tool") {
          return (
            <li key={index} className="flex flex-wrap items-center gap-1.5 text-slate-600">
              {step.running ? <Spinner className="h-3 w-3" /> : <span className="text-emerald-600">✓</span>}
              <span className="font-medium text-slate-800">{step.label}</span>
              <span className="truncate">{describeArgs(step.args)}</span>
              {step.summary && <span className="text-slate-400">→ {step.summary}</span>}
            </li>
          );
        }
        if (step.kind === "validation") {
          const verdict = VERDICTS[step.verdict] ?? { icon: "•", text: step.verdict, tone: "text-slate-600" };
          return (
            <li key={index} className={verdict.tone}>
              <span className="font-medium">
                {verdict.icon} {verdict.text}
              </span>
              {step.failures.length > 0 && (
                <ul className="mt-0.5 space-y-0.5 pl-4 text-slate-500">
                  {step.failures.map((failure, i) => (
                    <li key={i}>
                      “{failure.claim.length > 90 ? `${failure.claim.slice(0, 89)}…` : failure.claim}” —{" "}
                      {failure.reason}
                    </li>
                  ))}
                </ul>
              )}
            </li>
          );
        }
        return (
          <li key={index} className="font-medium text-indigo-700">
            ↻ {step.strategy === "relaxed_search" ? "Retrying with a broader search" : "Rewriting the answer"} (attempt{" "}
            {step.attempt}): {step.reason}
          </li>
        );
      })}
    </ol>
  );
}
