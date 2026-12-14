"""Turn the 4 raw contexts into a compact, verifiable FACTS dict.

Everything the composer (LLM or template) may say must come from here.
Placeholder trigger payloads (generated dataset) are dropped so they can't
leak as fake facts.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Optional

CUSTOMER_KINDS = {"recall_due", "customer_lapsed_soft", "customer_lapsed_hard", "appointment_tomorrow",
                  "chronic_refill_due", "trial_followup", "wedding_package_followup"}


def owner_name(merchant: dict) -> str:
    ident = merchant.get("identity", {})
    return ident.get("owner_first_name") or (ident.get("name") or "there").split()[0]


def salutation(merchant: dict, category: dict) -> str:
    o = owner_name(merchant)
    if category.get("slug") == "dentists":
        return o if o.startswith("Dr.") else f"Dr. {o}"
    return f"Hi {o}"


def speaks_hindi(merchant: dict) -> bool:
    return "hi" in (merchant.get("identity", {}).get("languages") or [])


def customer_hinglish(customer: Optional[dict]) -> bool:
    pref = ((customer or {}).get("identity", {}).get("language_pref") or "").lower()
    return pref.startswith("hi")


def pct(x: Optional[float], signed: bool = False) -> str:
    if x is None:
        return ""
    raw = abs(x) * 100 if abs(x) < 5 else abs(x)
    v = round(raw, 1) if raw < 10 and round(raw, 1) != round(raw) else round(raw)
    if signed:
        return f"{'+' if x >= 0 else '-'}{v}%"
    return f"{v}%"


def inr(n: Any) -> str:
    try:
        return f"₹{int(n):,}"
    except Exception:
        return f"₹{n}"


def nice_date(iso: Optional[str]) -> Optional[str]:
    if not iso:
        return None
    try:
        d = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return d.strftime("%-d %b")
    except Exception:
        return iso


METRIC_NAMES = {"review_count": "reviews", "views": "profile views", "calls": "calls", "ctr": "click-through rate"}
_ABBR = re.compile(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bSt)(?<!\bvs)(?<!\bNo)(?<!\b[A-Z])\.\s+")


def humanize(token: str) -> str:
    token = token or ""
    return METRIC_NAMES.get(token, token.replace("_", " ").strip())


def first_sentence(text: Optional[str]) -> str:
    if not text:
        return ""
    return _ABBR.split(text.strip(), maxsplit=1)[0].rstrip(".")


def is_placeholder(trigger: dict) -> bool:
    return bool((trigger.get("payload") or {}).get("placeholder"))


def active_offers(merchant: dict) -> List[str]:
    return [o["title"] for o in merchant.get("offers") or [] if o.get("status") == "active" and o.get("title")]


def catalog_offer(category: dict, audience: Optional[str] = None) -> Optional[str]:
    cat = category.get("offer_catalog") or []
    if audience:
        for o in cat:
            if o.get("audience") == audience:
                return o.get("title")
    return cat[0].get("title") if cat else None


def best_offer(merchant: dict, category: dict) -> Optional[str]:
    a = active_offers(merchant)
    return a[0] if a else None


def pick_digest(category: dict, kinds: List[str]) -> Optional[dict]:
    for k in kinds:
        for d in category.get("digest") or []:
            if d.get("kind") == k:
                return d
    return None


def build_facts(ctx: dict) -> Dict[str, Any]:
    t, m, cat, cust = ctx["trigger"], ctx["merchant"], ctx["category"], ctx.get("customer")
    ident = m.get("identity", {})
    perf = m.get("performance", {})
    facts: Dict[str, Any] = {
        "trigger": {
            "kind": t.get("kind"),
            "scope": t.get("scope"),
            "urgency": t.get("urgency"),
            "payload": {} if is_placeholder(t) else (t.get("payload") or {}),
            "expires_at": t.get("expires_at"),
        },
        "merchant": {
            "business_name": ident.get("name"),
            "owner_first_name": owner_name(m),
            "salutation": salutation(m, cat),
            "city": ident.get("city"), "locality": ident.get("locality"),
            "languages": ident.get("languages"),
            "verified_on_google": ident.get("verified"),
            "subscription": m.get("subscription"),
            "performance_30d": perf,
            "active_offers": active_offers(m),
            "signals": m.get("signals") or [],
            "review_themes": m.get("review_themes") or [],
            "customer_aggregate": m.get("customer_aggregate") or {},
            "recent_conversation": [{"from": h.get("from"), "body": (h.get("body") or "")[:450]}
                                    for h in (m.get("conversation_history") or [])[-3:]],
        },
        "category": {
            "slug": cat.get("slug"),
            "voice": _compact_voice(cat.get("voice") or {}),
            "peer_stats": cat.get("peer_stats"),
            "offer_catalog_suggestions": relevant_catalog(cat, t),
            "seasonal_beats": (cat.get("seasonal_beats") or [])[:2],
        },
    }
    if ctx.get("digest_item"):
        facts["digest_item"] = ctx["digest_item"]
    if cust:
        facts["customer"] = {
            "name": cust.get("identity", {}).get("name"),
            "language_pref": cust.get("identity", {}).get("language_pref"),
            "relationship": cust.get("relationship"),
            "state": cust.get("state"),
            "preferences": cust.get("preferences"),
            "consent_scope": (cust.get("consent") or {}).get("scope"),
        }
    return facts


_STOP = {"the", "and", "for", "with", "a", "an", "of", "to", "in", "on", "program", "package", "plan", "due"}


def topic_words(trigger: dict) -> set:
    p = trigger.get("payload") or {}
    text = " ".join(str(p.get(k, "")) for k in ("intent_topic", "merchant_last_message", "theme", "festival", "season"))
    text += " " + str(trigger.get("kind", ""))
    return {w for w in re.split(r"[^a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOP}


def relevant_catalog(category: dict, trigger: dict) -> list:
    """Catalog offers sharing words with the trigger topic first, then the top 3."""
    cat = [o.get("title") for o in (category.get("offer_catalog") or []) if o.get("title")]
    words = topic_words(trigger)
    matched = [t for t in cat if words & {w for w in re.split(r"[^a-z0-9]+", t.lower()) if len(w) > 2}]
    out = matched + [t for t in cat if t not in matched]
    return out[:4]


def _compact_voice(v: dict) -> dict:
    return {"tone": v.get("tone"), "register": v.get("register"), "code_mix": v.get("code_mix"),
            "vocab_taboo": v.get("vocab_taboo"), "vocab_allowed": (v.get("vocab_allowed") or [])[:8]}


# ---------- anti-fabrication: every number in the body must exist in facts ----------
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def allowed_numbers(obj: Any, out: Optional[set] = None) -> set:
    if out is None:
        out = set()
    if isinstance(obj, dict):
        for v in obj.values():
            allowed_numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            allowed_numbers(v, out)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        _add_num(out, obj)
    elif isinstance(obj, str):
        for tok in _NUM.findall(obj):
            try:
                _add_num(out, float(tok.replace(",", "")))
            except ValueError:
                pass
    return out


def _add_num(out: set, v: float) -> None:
    out.add(_k(v))
    out.add(_k(abs(v)))
    if abs(v) < 5:  # ratio -> percentage
        out.add(_k(round(abs(v) * 100)))
        out.add(_k(round(abs(v) * 100, 1)))
    if abs(v) >= 1000:  # 2100 -> "2.1k" style rounding
        out.add(_k(round(v / 1000, 1)))
        out.add(_k(round(v / 1000)))


def _k(v: float) -> str:
    v = float(v)
    return str(int(v)) if v.is_integer() else f"{v:g}"


def unknown_numbers(body: str, facts: dict, extra: Optional[set] = None) -> List[str]:
    allowed = allowed_numbers(facts) | (extra or set())
    bad = []
    for tok in _NUM.findall(body or ""):
        try:
            v = float(tok.replace(",", ""))
        except ValueError:
            continue
        if v <= 12:  # small counts, list numbers, months, "reply 1/2"
            continue
        if _k(v) not in allowed:
            bad.append(tok)
    return bad
