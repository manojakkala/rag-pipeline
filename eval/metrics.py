"""
eval/metrics.py  —  Stage 7: a simple health DASHBOARD built from traces.

Reads one JSON trace per line and prints the few numbers you watch to know the system is healthy:
how many requests, which paths were used, time per step, and how often it could NOT answer.
A rising "can't answer" rate is often the first sign something broke (e.g. documents stopped loading).

Where the traces come from (both formats are understood):
  - LIVE traffic: the web server logs one `TRACE {...}` line per request; set TRACE_FILE on the server
    to also append them to a file, then point this script at it (same TRACE_FILE variable).
  - OFFLINE runs: eval/trace.py writes eval/traces.jsonl (the default here).

Run:  .venv\\Scripts\\python.exe eval\\metrics.py
"""
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

TRACES = Path(os.environ.get("TRACE_FILE", "eval/traces.jsonl"))
if not TRACES.exists():
    sys.exit(f"No traces found at {TRACES}. Run eval/trace.py, or set TRACE_FILE on the server.")

rows = [json.loads(l) for l in TRACES.read_text(encoding="utf-8").splitlines() if l.strip()]
print(f"requests traced: {len(rows)}  (from {TRACES})\n")


def route_of(r):
    """Live traces carry `route`; offline ones keep it in the route span's `decision`."""
    if r.get("route"):
        return r["route"]
    return next((s.get("decision") for s in r["spans"] if s["stage"] == "route"), "?")


def grounded_of(r):
    """True/False for answers that were fact-checked, None for routes that weren't (chat, API...)."""
    if "grounded" in r:
        return r["grounded"]
    return next((s["grounded"] for s in r["spans"] if "grounded" in s), None)


# --- which path did each request take? ---
print("route mix:", dict(Counter(route_of(r) for r in rows)))

# --- time per step (average and p95 = "almost the worst case") ---
stage_ms = defaultdict(list)
for r in rows:
    for s in r["spans"]:
        stage_ms[s["stage"]].append(s["ms"])
print("\ntime per step (ms):")
for stage, vals in stage_ms.items():
    v = sorted(vals)
    p95 = v[min(len(v) - 1, int(0.95 * len(v)))]
    print(f"  {stage:24} avg={round(statistics.mean(vals)):>6}  p95={p95:>6}  n={len(vals)}")

# --- the key health gauge: how often it could NOT answer ---
checked = [g for g in (grounded_of(r) for r in rows) if g is not None]
cant = sum(1 for g in checked if not g)
if checked:
    print(f'\n"can\'t answer" rate: {cant / len(checked):.0%}  ({cant}/{len(checked)})  <- WATCH THIS; a spike = trouble')

# --- alerts: draw a red line on the gauges and warn if crossed ---
print("\nalerts:")
alerts = []
if checked and (cant / len(checked)) > 0.20:
    alerts.append(f'"can\'t answer" rate {cant / len(checked):.0%} is over the 20% line')
retrieval = [ms for stage, vals in stage_ms.items() if stage.startswith("retrieve") for ms in vals]
if retrieval and max(retrieval) > 8000:
    alerts.append(f"retrieval hit {max(retrieval)}ms (over the 8000ms line)")
errors = sum(1 for r in rows if route_of(r) == "error")
if errors:
    alerts.append(f"{errors} request(s) ended in an error")
busy = sum(1 for r in rows if route_of(r) == "busy")
if busy:                                        # the model provider refused: free-tier limit reached
    alerts.append(f"{busy} request(s) were refused by the model provider's rate limit (raise the tier or lower our limits)")
for a in alerts:
    print(f"  ALERT: {a}")
if not alerts:
    print("  all gauges green")
