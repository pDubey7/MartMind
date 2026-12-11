"""Stopwatch page for timing listing effort by hand: manual form (A) vs upload + review (B).

    uv run python scripts/listing_timer.py --n 5          # then open http://127.0.0.1:8765
    uv run python scripts/listing_timer.py --render-only  # rebuild the METRICS.md table

Needs the API running (``docker compose up`` or ``uvicorn app.main:app``). The page
is served by this script, which also proxies ``/api/*`` to the API, so no CORS change
is needed.

* **Flow A, manual**: press Start (the image appears and the clock runs), type the
  listing into the form, Save. The clock stops when ``POST /products`` succeeds.
* **Flow B, upload + review**: press Start, choose the image, wait for extraction,
  fix the prefilled form, then Approve. The clock stops when the draft is approved
  (``POST /ingest/drafts/{id}/approve``) or, if it was auto-published, when the
  corrections are saved (``PATCH /products/{id}``). Fields you changed are counted.

Each run is appended to ``eval/results/listing_timing.json`` and the table between
the ``listing-timing`` markers in ``docs/METRICS.md`` is rewritten. Nothing here
invents a time: rows only come from runs you record. Quota: A costs one embedding
call per listing; B costs one vision call plus one embedding call (two if an
auto-published listing is corrected, since the PATCH re-indexes it).
"""

from __future__ import annotations

import argparse
import json
import statistics
import urllib.error
import urllib.request
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "eval" / "results" / "listing_timing.json"
METRICS = ROOT / "docs" / "METRICS.md"
START, END = "<!-- listing-timing:start -->", "<!-- listing-timing:end -->"


# --- Records and the METRICS.md table ------------------------------------------------


def load_records() -> list[dict[str, Any]]:
    return json.loads(RECORDS.read_text())["runs"] if RECORDS.exists() else []


def save_records(runs: list[dict[str, Any]]) -> None:
    RECORDS.parent.mkdir(parents=True, exist_ok=True)
    RECORDS.write_text(json.dumps({"runs": runs}, indent=1) + "\n")


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _fmt(value: float | None, digits: int = 1) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def render_table(runs: list[dict[str, Any]]) -> str:
    """One row per image: its A time, B time and B corrections (medians if repeated)."""
    images: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for run in runs:
        images.setdefault(run["image"], {"A": [], "B": []})[run["flow"]].append(run)
    lines = [
        f"Recorded runs: {len(runs)} (A: {sum(r['flow'] == 'A' for r in runs)}, "
        f"B: {sum(r['flow'] == 'B' for r in runs)}). Written by `scripts/listing_timer.py`; "
        "times are a person's, measured with its stopwatch.",
        "",
        "| # | Image | A: manual (s) | B: upload + review (s) | B: model wait (s) "
        "| B: fields corrected |",
        "|---|---|---|---|---|---|",
    ]
    for i, (image, flows) in enumerate(images.items(), start=1):
        a = [r["seconds"] for r in flows["A"]]
        b = [r["seconds"] for r in flows["B"]]
        wait = [r.get("model_wait_s") or 0.0 for r in flows["B"]]
        fixed = [float(r.get("fields_corrected") or 0) for r in flows["B"]]
        lines.append(f"| {i} | {image} | {_fmt(_median(a))} | {_fmt(_median(b))} | "
                     f"{_fmt(_median(wait))} | {_fmt(_median(fixed), 0)} |")
    a_all = [r["seconds"] for r in runs if r["flow"] == "A"]
    b_all = [r["seconds"] for r in runs if r["flow"] == "B"]
    ma, mb = _median(a_all), _median(b_all)
    b_wait = _median([r.get("model_wait_s") or 0.0 for r in runs if r["flow"] == "B"])
    b_fixed = _median([float(r.get("fields_corrected") or 0) for r in runs if r["flow"] == "B"])
    if not runs:
        lines.append("| | *no runs recorded yet* | | | | |")
    else:
        lines.append(f"| **median** | | **{_fmt(ma)}** | **{_fmt(mb)}** | {_fmt(b_wait)} | "
                     f"{_fmt(b_fixed, 0)} |")
    reduction = (ma - mb) / ma if ma and mb is not None else None
    lines += ["", "Time reduction, median (A - B) / A: "
              + (f"**{reduction:.0%}**" if reduction is not None else "not measured yet")]
    return "\n".join(lines)


def write_metrics(runs: list[dict[str, Any]]) -> None:
    text = METRICS.read_text()
    if START not in text or END not in text:
        raise SystemExit(f"{METRICS} has no {START} ... {END} block")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    METRICS.write_text(f"{head}{START}\n{render_table(runs)}\n{END}{tail}")


# --- HTTP: page, proxy, record -----------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    api: str = "http://127.0.0.1:8000"
    target: int = 5

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 (stdlib name)
        pass

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: Any) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json")

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def _proxy(self, method: str) -> None:
        body = self._body() if method in {"POST", "PATCH"} else None
        request = urllib.request.Request(self.api + self.path[len("/api"):], data=body,
                                         method=method)
        if body is not None:
            request.add_header("Content-Type", self.headers.get("Content-Type", ""))
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                self._send(response.status, response.read(),
                           response.headers.get("Content-Type", "application/json"))
        except urllib.error.HTTPError as exc:
            self._send(exc.code, exc.read(), exc.headers.get("Content-Type", "text/plain"))
        except urllib.error.URLError as exc:
            self._json(502, {"detail": f"API not reachable at {self.api}: {exc.reason}"})

    def do_GET(self) -> None:
        if self.path.startswith("/api/"):
            self._proxy("GET")
        elif self.path == "/runs":
            self._json(200, {"runs": load_records(), "target": self.target})
        else:
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")

    def do_PATCH(self) -> None:
        self._proxy("PATCH")

    def do_DELETE(self) -> None:
        self._proxy("DELETE")

    def do_POST(self) -> None:
        if self.path.startswith("/api/"):
            self._proxy("POST")
            return
        runs = load_records()
        if self.path == "/record":
            run = json.loads(self._body())
            if run.get("flow") not in {"A", "B"} or not isinstance(run.get("seconds"), int | float):
                self._json(422, {"detail": "flow must be A or B and seconds a number"})
                return
            run["recorded_at"] = datetime.now(UTC).isoformat(timespec="seconds")
            runs.append(run)
        elif self.path == "/discard-last":
            runs = runs[:-1]
        else:
            self._json(404, {"detail": "not found"})
            return
        save_records(runs)
        write_metrics(runs)
        self._json(200, {"runs": runs, "target": self.target})


PAGE = (Path(__file__).with_suffix(".html")).read_text()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="MartMind API base URL")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--n", type=int, default=5, help="listings to time per flow")
    parser.add_argument("--render-only", action="store_true",
                        help="rewrite the METRICS.md table from saved runs and exit")
    args = parser.parse_args(argv)
    if args.render_only:
        write_metrics(load_records())
        return 0
    Handler.api, Handler.target = args.api.rstrip("/"), args.n
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Listing timer on http://127.0.0.1:{args.port} (API {Handler.api}); Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
