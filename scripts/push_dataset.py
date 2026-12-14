#!/usr/bin/env python3
"""Local harness: push the expanded dataset to the bot, verify counts, tick the
30 canonical test pairs and write submission.jsonl.

Usage:
    python dataset/generate_dataset.py --seed-dir dataset --out dataset/expanded
    BOT_URL=http://localhost:8080 python scripts/push_dataset.py [--expanded dataset/expanded] [--no-triggers]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib import error, request

BOT_URL = os.getenv("BOT_URL", "http://localhost:8080").rstrip("/")


def call(method: str, path: str, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = request.Request(BOT_URL + path, data=data, method=method, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.time() - t0
    except error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.time() - t0


def load_dir(d: Path):
    return [json.load(open(f)) for f in sorted(d.glob("*.json"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expanded", default=str(Path(__file__).resolve().parent.parent / "dataset" / "expanded"))
    ap.add_argument("--out", default="submission.jsonl")
    args = ap.parse_args()
    exp = Path(args.expanded)
    now = datetime.now(timezone.utc).isoformat()

    print("healthz:", call("GET", "/v1/healthz")[1])
    groups = [("category", load_dir(exp / "categories"), "slug"),
              ("merchant", load_dir(exp / "merchants"), "merchant_id"),
              ("customer", load_dir(exp / "customers"), "customer_id"),
              ("trigger", load_dir(exp / "triggers"), "id")]
    for scope, items, key in groups:
        bad = 0
        for it in items:
            st, resp, _ = call("POST", "/v1/context", {"scope": scope, "context_id": it[key], "version": 1,
                                                       "payload": it, "delivered_at": now})
            if not (st == 200 and resp.get("accepted")) and not (st == 409):
                bad += 1
                print("  FAIL", scope, it[key], st, resp)
        print(f"pushed {len(items)} {scope} ({bad} failures)")

    _, hz, _ = call("GET", "/v1/healthz")
    print("healthz after push:", hz["contexts_loaded"])
    expect = {"category": 5, "merchant": 50, "customer": 200, "trigger": 100}
    print("counts OK" if hz["contexts_loaded"] == expect else f"COUNT MISMATCH, expected {expect}")

    # idempotency checks
    cat = load_dir(exp / "categories")[0]
    st, r, _ = call("POST", "/v1/context", {"scope": "category", "context_id": cat["slug"], "version": 1, "payload": cat, "delivered_at": now})
    print("re-push same version ->", st, r)
    st, r, _ = call("POST", "/v1/context", {"scope": "nope", "context_id": "x", "version": 1, "payload": {}, "delivered_at": now})
    print("invalid scope ->", st, r)

    pairs = json.load(open(exp / "test_pairs.json"))["pairs"]
    with open(args.out, "w") as f:
        for p in pairs:
            st, r, dt = call("POST", "/v1/tick", {"now": now, "available_triggers": [p["trigger_id"]]})
            acts = r.get("actions", [])
            if not acts:
                print(f"{p['test_id']}  (no action) {dt:.1f}s")
                line = {"test_id": p["test_id"], "body": "", "cta": "none", "send_as": "vera", "suppression_key": "", "rationale": "bot chose not to send"}
            else:
                a = acts[0]
                print(f"{p['test_id']} {a['send_as']:<18} {dt:4.1f}s  {a['body'][:150]}")
                line = {"test_id": p["test_id"], **{k: a[k] for k in ("body", "cta", "send_as", "suppression_key", "rationale")}}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
