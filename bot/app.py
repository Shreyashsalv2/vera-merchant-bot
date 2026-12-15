"""Vera bot — FastAPI app exposing the 5 judge endpoints (+ optional teardown).

Run:  uvicorn bot.app:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .composer import compose, customer_reachable, is_customer_facing, template_compose
from .conversations import ConversationStore
from .llm import llm
from .replies import ReplyEngine
from .store import SCOPES, ContextStore, merchant_in_scope

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("vera")

START = time.time()
TICK_BUDGET_S = float(os.getenv("TICK_BUDGET_S", "9"))
REPLY_GUARD_S = float(os.getenv("REPLY_GUARD_S", "8"))  # judge budget for /v1/reply is 10s
MAX_ACTIONS = 20

app = FastAPI(title="Vera bot", version=os.getenv("BOT_VERSION", "1.0.0"))
store = ContextStore()
convs = ConversationStore()
replies = ReplyEngine(store, convs)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


# ------------------------------------------------------------------ models
class CtxBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: Dict[str, Any]
    delivered_at: Optional[str] = None


class TickBody(BaseModel):
    now: Optional[str] = None
    available_triggers: List[str] = []


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str = ""
    received_at: Optional[str] = None
    turn_number: Optional[int] = None


# ------------------------------------------------------------------ endpoints
@app.api_route("/", methods=["GET", "HEAD"])
async def root():
    return {"service": "vera-bot", "endpoints": ["/v1/context", "/v1/tick", "/v1/reply", "/v1/healthz", "/v1/metadata"]}


@app.api_route("/v1/healthz", methods=["GET", "HEAD"])  # HEAD: uptime monitors
async def healthz():
    return {"status": "ok", "uptime_seconds": int(time.time() - START), "contexts_loaded": store.counts()}


@app.get("/v1/metadata")
async def metadata():
    members = [m.strip() for m in os.getenv("TEAM_MEMBERS", "").split(",") if m.strip()]
    return {
        "team_name": os.getenv("TEAM_NAME", "Team Vera"),
        "team_members": members,
        "model": f"groq/{llm.model}" if llm.enabled else "template-only",
        "approach": "4-context resolver (trigger->merchant->category[+customer, digest item]) -> facts-only Groq composer "
                    "with numeric anti-fabrication check + per-trigger-kind template fallback; rule-first reply engine "
                    "(auto-reply/opt-out/commitment/off-topic) with LLM for open turns",
        "contact_email": os.getenv("CONTACT_EMAIL", ""),
        "version": os.getenv("BOT_VERSION", "1.0.0"),
        "submitted_at": os.getenv("SUBMITTED_AT", _now_iso()),
    }


@app.post("/v1/context")
async def push_context(body: CtxBody):
    if body.scope not in SCOPES:
        return JSONResponse(status_code=400, content={"accepted": False, "reason": "invalid_scope",
                                                      "details": f"scope must be one of {list(SCOPES)}"})
    if not isinstance(body.payload, dict) or not body.context_id:
        return JSONResponse(status_code=400, content={"accepted": False, "reason": "invalid_payload", "details": "payload must be an object"})
    accepted, current = store.put(body.scope, body.context_id, body.version, body.payload)
    if not accepted:
        return JSONResponse(status_code=409, content={"accepted": False, "reason": "stale_version", "current_version": current})
    return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}", "stored_at": _now_iso()}


@app.post("/v1/tick")
async def tick(body: TickBody):
    candidates = []
    seen_recipients = set()
    triggers = []
    for tid in dict.fromkeys(body.available_triggers):  # dedupe, keep order
        ctx = store.resolve(tid)
        if ctx:
            triggers.append(ctx)
    # most urgent first
    triggers.sort(key=lambda c: -(c["trigger"].get("urgency") or 0))

    for ctx in triggers:
        t, m = ctx["trigger"], ctx["merchant"]
        mid = m.get("merchant_id")
        skey = t.get("suppression_key") or t.get("id")
        if skey in convs.used_suppression or mid in convs.opted_out_merchants:
            continue
        if not merchant_in_scope(ctx["category"], t):
            continue
        if ctx.get("customer") and not customer_reachable(ctx["customer"]):
            continue
        recipient = ("customer", ctx["customer"]["customer_id"]) if is_customer_facing(ctx) else ("merchant", mid)
        if recipient in seen_recipients:  # one message per recipient per tick
            continue
        seen_recipients.add(recipient)
        candidates.append(ctx)
        if len(candidates) >= MAX_ACTIONS:
            break

    if not candidates:
        return {"actions": []}

    # compose concurrently; anything not done in budget falls back to the template
    tasks = [asyncio.create_task(compose(ctx)) for ctx in candidates]
    done, pending = await asyncio.wait(tasks, timeout=TICK_BUDGET_S)
    for p in pending:
        p.cancel()

    actions = []
    for ctx, task in zip(candidates, tasks):
        msg = None
        if task in done and not task.cancelled() and task.exception() is None:
            msg = task.result()
        if msg is None:
            msg = template_compose(ctx)
        conv_id = f"conv_{ctx['trigger'].get('id')}_{uuid.uuid4().hex[:6]}"
        conv = convs.get_or_create(conv_id, merchant_id=msg["merchant_id"], customer_id=msg["customer_id"],
                                   trigger_id=msg["trigger_id"], send_as=msg["send_as"])
        convs.record_out(conv, msg["body"])
        convs.used_suppression.add(msg["suppression_key"])
        actions.append({"conversation_id": conv_id, **msg})
    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    try:
        return await asyncio.wait_for(replies.handle(body.model_dump()), timeout=REPLY_GUARD_S)
    except asyncio.TimeoutError:
        return {"action": "wait", "wait_seconds": 1800, "rationale": "Internal timeout composing reply; backing off rather than sending something unvetted."}


@app.post("/v1/teardown")
async def teardown():
    store.clear()
    convs.clear()
    return {"ok": True}


@app.exception_handler(Exception)
async def on_error(request: Request, exc: Exception):
    log.exception("unhandled error on %s", request.url.path)
    if request.url.path == "/v1/tick":
        return JSONResponse(status_code=200, content={"actions": []})
    if request.url.path == "/v1/reply":
        return JSONResponse(status_code=200, content={"action": "wait", "wait_seconds": 1800, "rationale": "Internal error; backing off."})
    return JSONResponse(status_code=500, content={"error": "internal"})
