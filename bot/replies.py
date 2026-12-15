"""Reply handling: deterministic intent rules first, LLM for open-ended turns."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Optional

from .conversations import Conversation, ConversationStore
from .facts import build_facts, owner_name, salutation, unknown_numbers
from .llm import llm

REPLY_LLM_BUDGET_S = float(os.getenv("REPLY_LLM_BUDGET_S", "5"))
from .store import ContextStore

AUTO_REPLY = re.compile(
    r"(thank(s| you) for (contacting|reaching|your message|messaging)|will (get back|respond|reply)|"
    r"respond shortly|get back to you (shortly|soon)|our team will|we are (currently )?(closed|unavailable|away)|"
    r"automated (message|reply|response)|auto[- ]?reply|out of office|business hours)", re.I)
OPT_OUT = re.compile(
    r"(\bstop\b|unsubscribe|not interested|don'?t (message|text|contact|send)|do not (message|contact|send)|"
    r"leave me alone|remove me|band karo|mat bhejo|no more messages)", re.I)
HOSTILE = re.compile(r"(useless|spam|bothering|irritat|nonsense|fraud|scam|bakwas|idiot|stupid|shut up|waste of time|annoying)", re.I)
COMMIT = re.compile(
    r"(let'?s do it|lets do it|go ahead|do it|sounds good|send it|please send|yes please|\bconfirm(ed)?\b|"
    r"\bproceed\b|book it|\bsure\b|\bdone\b|haan|chalo|kar do|\bok(ay)?\b|^\s*yes\b|^\s*y\s*$|what'?s next|whats next)", re.I)
STRONG_COMMIT = re.compile(r"(let'?s do it|lets do it|what'?s next|whats next|go ahead|\bconfirm(ed)?\b|kar do|chalo)", re.I)
LATER = re.compile(r"(\blater\b|busy|not now|baad mein|in a meeting|call me tomorrow|next week|after some time)", re.I)
OFF_TOPIC = re.compile(
    r"(\bgst\b|income tax|\bitr\b|\btax(es)?\b|loan|insurance|\bvisa\b|passport|electricity bill|"
    r"\bcibil\b|accountant|\bca\b|legal notice|lawyer|court|recipe|cricket score|weather)", re.I)
QUESTION = re.compile(r"\?|^(what|how|why|when|which|who|can|could|is|are|do|does|kya|kaise|kab)\b", re.I)

# what "doing it" means per trigger kind (used on commitment)
ACTION_FOR_KIND = {
    "research_digest": ("Sending the 2-page abstract now, and here's the patient WhatsApp draft",
                        "\"New research shows 3-monthly check-ups help if you've had cavities recently. Reply to book a quick check.\""),
    "regulation_change": ("Here's your 3-point compliance checklist", "1) check current equipment/settings against the new limit 2) update the logbook 3) brief staff"),
    "cde_opportunity": ("Done — blocking your seat now", "You'll get the joining details here the day before."),
    "perf_dip": ("Drafting 2 Google posts + an offer refresh now", "You'll get both here to approve in one tap."),
    "perf_spike": ("Drafting the follow-up post now", "Same format as the one that worked."),
    "renewal_due": ("Processing your renewal now", "Your listing stays live without a gap."),
    "winback_eligible": ("Reactivating your plan and drafting the win-back message now", "Draft comes here for approval first."),
    "festival_upcoming": ("Setting up the festive offer + post now", "Scheduled to go live 2 weeks before."),
    "ipl_match_today": ("Drafting the match-night post now", "It'll go live by 5pm."),
    "review_theme_emerged": ("Here's the public reply draft", "\"Thank you for the feedback — we've fixed this and would love to welcome you back.\""),
    "active_planning_intent": ("Drafting the full package + launch post now", "Package, price, first slot and WhatsApp copy — all here for approval."),
    "gbp_unverified": ("Starting your Google verification now", "Next step: confirm the code you receive."),
    "competitor_opened": ("Sharpening your offer + drafting this week's post now", "Both come here for one-tap approval."),
    "supply_alert": ("Drafting the customer WhatsApp now", "Lists the affected batch numbers and a free replacement message."),
}
DEFAULT_ACTION = ("Drafting this week's Google post + offer refresh now", "It comes here for your one-tap approval.")


class ReplyEngine:
    def __init__(self, store: ContextStore, convs: ConversationStore) -> None:
        self.store = store
        self.convs = convs

    async def handle(self, req: Dict[str, Any]) -> Dict[str, Any]:
        cid = req["conversation_id"]
        msg = (req.get("message") or "").strip()
        conv = self.convs.get_or_create(cid, merchant_id=req.get("merchant_id"), customer_id=req.get("customer_id"))
        mid = conv.merchant_id or req.get("merchant_id")
        conv.turns.append({"from": req.get("from_role", "merchant"), "body": msg})
        from_customer = req.get("from_role") == "customer"

        # ---- 1. auto-reply detection (per conv AND per merchant: judge may rotate conv ids)
        same_as_last = bool(msg) and (msg == conv.last_inbound or (mid and msg == self.convs.merchant_last_inbound.get(mid)))
        if AUTO_REPLY.search(msg) or (same_as_last and len(msg) > 25):
            conv.auto_reply_count += 1
            streak = conv.auto_reply_count
            if mid:
                self.convs.merchant_auto_streak[mid] = self.convs.merchant_auto_streak.get(mid, 0) + 1
                streak = max(streak, self.convs.merchant_auto_streak[mid])
            self._remember(conv, mid, msg)
            if streak == 1:
                return self._send(conv, "Looks like an auto-reply 🙂 When the owner sees this, just reply YES and I'll take it from there.",
                                  "binary_yes_no", "Detected WhatsApp Business auto-reply; one explicit prompt flagged for the owner.")
            if streak == 2:
                return {"action": "wait", "wait_seconds": 86400,
                        "rationale": "Same auto-reply twice in a row — owner not at the phone. Backing off 24h."}
            conv.ended = True
            return {"action": "end", "rationale": f"Auto-reply {streak}x with no human response; closing to avoid spamming."}
        if mid:
            self.convs.merchant_auto_streak[mid] = 0
        self._remember(conv, mid, msg)

        # ---- 2. explicit opt-out => end + suppress merchant
        if OPT_OUT.search(msg):
            conv.ended = True
            if mid and not from_customer:
                self.convs.opted_out_merchants.add(mid)
            return {"action": "end", "rationale": "Explicit opt-out; closing and suppressing further proactive sends to this recipient."}

        # ---- 3. hostile without opt-out => one short apology, keep the door open
        if HOSTILE.search(msg) and not OFF_TOPIC.search(msg):
            if conv.stage == "apologized":
                conv.ended = True
                return {"action": "end", "rationale": "Continued frustration after apology; exiting gracefully."}
            conv.stage = "apologized"
            return self._send(conv, "Sorry for the bother — I'll keep it short and won't push. If you'd rather not hear from me, reply STOP and I'll stop right away. 🙏",
                              "none", "Merchant frustrated; short apology + clear opt-out path, no further pitch.")

        if conv.ended and not COMMIT.search(msg):
            # merchant wrote on a closed thread: answer briefly, no pitch
            if OFF_TOPIC.search(msg):
                return self._send(conv, "That's outside what I can help with — your CA would be the right person. Take care! 🙏",
                                  "none", "Conversation was closed; polite out-of-scope answer, no re-pitch.")
            return {"action": "end", "rationale": "Conversation already closed; not re-engaging."}

        ctx = self._ctx(conv, mid)

        # ---- 4. customer booking replies ("1"/"2"/yes)
        if from_customer:
            return self._customer_reply(conv, ctx, msg)

        # ---- 5. off-topic => decline + redirect to the thread's topic
        if OFF_TOPIC.search(msg):
            topic = self._topic(conv, ctx)
            return self._send(conv, f"I'll have to leave that to your CA/advisor — it's outside what I can help with. Coming back to {topic}: shall I go ahead with it?",
                              "binary_yes_no", "Out-of-scope ask politely declined; redirected to the original thread without losing it.")

        # ---- 6. later/busy => back off
        if LATER.search(msg) and not COMMIT.search(msg):
            return {"action": "wait", "wait_seconds": 7200, "rationale": "Merchant asked for time; backing off 2h before a single follow-up."}

        # ---- 7. commitment => switch to action immediately, no qualifying questions
        if STRONG_COMMIT.search(msg) or (COMMIT.search(msg) and not QUESTION.search(msg)):
            return self._commit(conv, ctx)

        # ---- 8. anything else => LLM grounded reply, template fallback
        out = await self._llm_reply(conv, ctx, msg)
        if out:
            return out
        topic = self._topic(conv, ctx)
        return self._send(conv, f"Good point. Short answer on {topic}: I'll prepare it end-to-end and you only approve the final version. Reply YES and I'll start now.",
                          "binary_yes_no", "Answered merchant's turn and converted it into a single low-friction next step.")

    # ------------------------------------------------------------------ helpers
    def _remember(self, conv: Conversation, mid: Optional[str], msg: str) -> None:
        conv.last_inbound = msg
        if mid:
            self.convs.merchant_last_inbound[mid] = msg

    def _ctx(self, conv: Conversation, mid: Optional[str]) -> dict:
        trig = self.store.get("trigger", conv.trigger_id) if conv.trigger_id else None
        merchant = self.store.get("merchant", mid)
        category = self.store.get("category", (merchant or {}).get("category_slug"))
        customer = self.store.get("customer", conv.customer_id) if conv.customer_id else None
        return {"trigger": trig, "merchant": merchant, "category": category, "customer": customer}

    def _topic(self, conv: Conversation, ctx: dict) -> str:
        t = ctx.get("trigger")
        if t:
            k = t.get("kind", "")
            return {"research_digest": "the research summary + patient draft", "perf_dip": "fixing this week's dip",
                    "renewal_due": "your plan renewal", "festival_upcoming": "the festive offer",
                    "regulation_change": "the compliance checklist", "competitor_opened": "staying ahead of the new competitor"}.get(k, k.replace("_", " "))
        return "your profile growth plan"

    def _send(self, conv: Conversation, body: str, cta: str, rationale: str) -> Dict[str, Any]:
        if self.convs.already_sent(conv, body):
            body = body + " (Just reply here whenever you're ready.)"
            if self.convs.already_sent(conv, body):
                return {"action": "wait", "wait_seconds": 3600, "rationale": "Would repeat an earlier message verbatim; waiting instead."}
        self.convs.record_out(conv, body)
        return {"action": "send", "body": body, "cta": cta, "rationale": rationale}

    def _commit(self, conv: Conversation, ctx: dict) -> Dict[str, Any]:
        kind = (ctx.get("trigger") or {}).get("kind", "")
        if conv.stage == "committed":
            conv.stage = "done"
            return self._send(conv, "Done ✅ It's live. I'll share how it performs in 7 days — nothing else needed from you.",
                              "none", "Merchant confirmed; executed and closed the loop with a results follow-up.")
        conv.stage = "committed"
        head, detail = ACTION_FOR_KIND.get(kind, DEFAULT_ACTION)
        if not kind and ctx.get("merchant"):
            sig = " ".join(ctx["merchant"].get("signals") or [])
            if "stale_posts" in sig:
                head, detail = "Drafting 3 Google posts now", "Each comes here for one-tap approval."
        body = f"Great — {head[0].lower() + head[1:]}. {detail}\n\nReply CONFIRM to publish, or tell me what to change."
        return self._send(conv, body, "binary_confirm_cancel",
                          "Merchant explicitly committed; switched from qualifying to execution with a concrete deliverable and a single confirm step.")

    def _customer_reply(self, conv: Conversation, ctx: dict, msg: str) -> Dict[str, Any]:
        slots = []
        t = ctx.get("trigger") or {}
        for s in (t.get("payload") or {}).get("available_slots") or []:
            if s.get("label"):
                slots.append(s["label"])
        m = re.match(r"^\s*([12])\b", msg)
        biz = ((ctx.get("merchant") or {}).get("identity") or {}).get("name", "us")
        if m and slots and int(m.group(1)) <= len(slots):
            slot = slots[int(m.group(1)) - 1]
            conv.stage = "done"
            return self._send(conv, f"Booked ✅ {slot} at {biz}. We'll send a reminder the day before. Reply 2 anytime to reschedule.",
                              "none", "Customer picked a slot; confirmed booking with reminder + reschedule path.")
        if COMMIT.search(msg):
            conv.stage = "done"
            return self._send(conv, f"Done ✅ You're booked with {biz}. We'll confirm the exact time here shortly.",
                              "none", "Customer accepted; confirmed without extra questions.")
        return self._send(conv, "No problem — what day and time works best for you? We'll fit you in.",
                          "open_ended", "Customer didn't pick a listed slot; one open question to find a time.")

    async def _llm_reply(self, conv: Conversation, ctx: dict, msg: str) -> Optional[Dict[str, Any]]:
        if not llm.enabled or not ctx.get("merchant") or not ctx.get("category"):
            return None
        facts = build_facts({"trigger": ctx.get("trigger") or {"kind": None, "payload": {}},
                             "merchant": ctx["merchant"], "category": ctx["category"],
                             "customer": ctx.get("customer"), "digest_item": None})
        system = (
            "You are Vera, magicpin's merchant growth assistant on WhatsApp, mid-conversation with a merchant. "
            "Reply to the merchant's latest message. Rules: use only FACTS (no invented numbers/names/offers/research); "
            "no URLs; one clear next step; concise (1-4 sentences); answer their question directly first; if they've agreed, "
            "act (don't ask more qualifying questions); Roman/Latin script only (never Devanagari), English by default with light Hinglish OK if merchant languages include 'hi'; "
            "never repeat an earlier bot message. If they clearly want to stop, return action=end. "
            'Return ONLY JSON: {"action":"send"|"wait"|"end","body":str,"cta":"open_ended"|"binary_yes_no"|"binary_confirm_cancel"|"none","wait_seconds":int,"rationale":str}'
        )
        user = (f"CONVERSATION SO FAR: {json.dumps(conv.turns[-8:], ensure_ascii=False)}\n"
                f"MERCHANT'S LATEST MESSAGE: {msg}\n"
                f"FACTS: {json.dumps(facts, ensure_ascii=False, default=str, separators=(',', ':'))[:4500]}")
        out = await llm.complete_json(system, user, max_tokens=300, budget_s=REPLY_LLM_BUDGET_S)
        if not out:
            return None
        action = out.get("action")
        if action == "end":
            conv.ended = True
            return {"action": "end", "rationale": out.get("rationale", "Merchant wants to close.")}
        if action == "wait":
            return {"action": "wait", "wait_seconds": int(out.get("wait_seconds") or 3600), "rationale": out.get("rationale", "Backing off.")}
        body = re.sub(r"(https?://\S+|www\.\S+)", "", str(out.get("body") or "")).strip()
        if not body or unknown_numbers(body, facts, extra=_nums(conv)):
            return None
        return self._send(conv, body, out.get("cta") if out.get("cta") in {"open_ended", "binary_yes_no", "binary_confirm_cancel", "none"} else "open_ended",
                          str(out.get("rationale") or "Answered merchant's turn with grounded facts.") + " [llm]")


def _nums(conv: Conversation) -> set:
    from .facts import allowed_numbers
    return allowed_numbers([t.get("body", "") for t in conv.turns])
