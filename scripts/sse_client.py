"""Print one ``/agent/chat/stream`` turn as it happens: tool steps, validation, answer.

    uv run python scripts/sse_client.py demo "Compare the PP lined pump with the gear pump"
    uv run python scripts/sse_client.py demo "Which has the lower MOQ?"   # same thread
    uv run python scripts/sse_client.py --url http://localhost:8077 t1 "550W solar panels?"

Token events are counted rather than printed: they are the unvalidated draft, and
the ``final`` event carries the validated answer.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import httpx


def _print_event(event: str, data: dict[str, Any], elapsed: float, tokens: int) -> None:
    t = f"{elapsed:5.1f}s"
    if event == "tool_start":
        print(f"{t} ▶ {data['label']:<28} {data['tool']}({json.dumps(data['args'])})")
    elif event == "tool_end":
        print(f"{t} ✓ {data['tool']:<28} -> {data['summary']} {data['product_ids']}")
    elif event == "validation":
        print(f"{t} ⚖ validation: {data['verdict']}")
        for failure in data.get("failures") or []:
            print(f"        ✗ {failure['reason']}  <-  \"{failure['claim'][:110]}\"")
    elif event == "retry":
        print(f"{t} ↻ retry #{data['attempt']} ({data['strategy']}): {data['reason']}")
    elif event == "error":
        print(f"{t} ERROR {data.get('status')}: {data.get('detail')}")
    elif event == "final":
        cited = [c["product_id"] for c in data["citations"]]
        print(
            f"{t} ■ final: grounded={data['grounded']} llm_calls={data['llm_calls']} "
            f"attempts={data['attempts']} cited={cited} dropped={data['dropped_claims']} "
            f"({tokens} token events)\n\n{data['answer']}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stream one agent turn and print its steps.")
    parser.add_argument("thread_id")
    parser.add_argument("message")
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)

    started = time.monotonic()
    tokens = 0
    body = {"thread_id": args.thread_id, "message": args.message}
    with httpx.stream(
        "POST", f"{args.url.rstrip('/')}/agent/chat/stream", json=body, timeout=args.timeout
    ) as response:
        if response.status_code != 200:
            print(f"HTTP {response.status_code}: {response.read().decode()}", file=sys.stderr)
            return 1
        event = "message"
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
                if event == "token":
                    tokens += 1
                else:
                    _print_event(event, data, time.monotonic() - started, tokens)
                if event == "error":
                    return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
