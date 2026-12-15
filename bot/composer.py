"""compose(category, merchant, trigger, customer) -> ComposedMessage dict.

Strategy: LLM (Groq) composes from a FACTS-only prompt; output is validated
(no URLs, no taboo words, no numbers absent from facts, non-empty). Any failure
=> deterministic per-trigger-kind template built from the same facts.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

from .facts import (CUSTOMER_KINDS, active_offers, best_offer, build_facts, catalog_offer, customer_hinglish,
                    first_sentence, humanize, inr, is_placeholder, nice_date, owner_name, pct, pick_digest, salutation,
                    unknown_numbers)
from .llm import llm

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
CTAS = {"binary_yes_no", "open_ended", "multi_choice_slot", "binary_confirm_cancel", "none"}


# ============================================================ public API
def is_customer_facing(ctx: dict) -> bool:
    t = ctx["trigger"]
    return (t.get("scope") == "customer" or t.get("kind") in CUSTOMER_KINDS) and bool(ctx.get("customer"))


def customer_reachable(customer: Optional[dict]) -> bool:
    if not customer:
        return False
    prefs = customer.get("preferences") or {}
    if prefs.get("reminder_opt_in") is False:
        return False
    if str(prefs.get("channel", "")).startswith("none"):
        return False
    return True


async def compose(ctx: dict, use_llm: bool = True) -> Dict[str, Any]:
    facts = build_facts(ctx)
    draft = plan_draft(ctx)
    if draft:
        facts["suggested_draft"] = draft
    base = template_compose(ctx)
    if use_llm and llm.enabled:
        out = await _llm_compose(ctx, facts, base)
        if out:
            return out
    return base


def template_compose(ctx: dict) -> Dict[str, Any]:
    t = ctx["trigger"]
    kind = t.get("kind") or "generic"
    customer_facing = is_customer_facing(ctx)
    if customer_facing:
        fn = CUSTOMER_TEMPLATES.get(kind, _c_generic)
        if kind == "chronic_refill_due" and ctx["category"].get("slug") != "pharmacies":
            fn = _c_generic  # generated dataset pairs refills with non-pharmacies
    elif t.get("scope") == "customer" or kind in CUSTOMER_KINDS:
        fn = _m_customer_followup  # customer-scoped trigger but customer context not pushed
    else:
        fn = MERCHANT_TEMPLATES.get(kind, _m_generic)
    body, cta, rationale, params = fn(ctx)
    return _finalize(ctx, body, cta, rationale, params, source="template")


# ============================================================ LLM path
SYSTEM = """You are Vera, magicpin's AI growth assistant for Indian local merchants, writing ONE WhatsApp message.

HARD RULES
1. Use ONLY facts in FACTS. Never invent numbers, names, competitors, offers, dates, research or citations. If a fact is missing, write around it.
2. Every number you write must appear in FACTS (ratios like 0.38 may be written as 38%).
3. No URLs. No words from voice.vocab_taboo. No internal jargon (no "trigger", "signal", "CTR_below_peer_median", "suppression", snake_case tokens).
4. One clear call-to-action only, and it is the LAST sentence. Low friction: a YES/NO, a slot choice, or a single short question. Prefer effort externalization ("I've drafted X — reply YES and it goes live").
5. Open with the salutation given (merchant-facing) or the customer's name (customer-facing). Be concise: 2-5 short sentences, max ~600 chars.
6. Voice: follow category.voice.tone (dentists = peer-clinical colleague; salons = warm practical; restaurants = operator-to-operator; gyms = energetic coach; pharmacies = trustworthy precise). Not salesy.
7. Language: ALWAYS Latin/Roman script — never Devanagari or other scripts. If category.voice.code_mix says hindi_english_natural (or some_hindi) and merchant languages include "hi", weave in ONE natural Hinglish phrase (e.g. "ek quick update", "aapke liye ready hai", "bas YES bol dijiye"); keep facts and the CTA clear. Customer-facing with language_pref "hi"/"hi-en mix": write natural Hinglish (Roman script), mostly Hinglish with English facts. Customer "english": English only.
8. Lead with the WHY-NOW from the trigger. Include at least TWO verifiable anchors (number, date, source, offer price) — one from trigger.payload when it has data. Use loss-aversion or curiosity honestly.
8b. Social proof: when category.peer_stats has a comparable metric (avg_calls_30d, avg_views_30d, avg_ctr, avg_rating, avg_review_count, retention), include ONE peer comparison labelled as such ("similar salons nearby average 28 calls/month vs your 22").
8c. Open in the category's own style — see STYLE EXAMPLES — no preamble, no self-introduction.
9. Planning/intent kinds (active_planning_intent, curious_ask_due follow-ups): the merchant already asked — deliver a CONCRETE draft (name, price, schedule, audience, launch step) built from merchant.recent_conversation, active_offers, customer_aggregate and offer_catalog_suggestions. Reuse any numbers already proposed in recent_conversation. Never answer with generic steps.
9b. If FACTS has suggested_draft, present THAT package concretely (name, price, minimum/batch, timing, value per order/batch) — its numbers are pre-approved; do not invent other prices.
9a. Anchor first on facts from trigger.payload, performance_30d (views/calls/ctr), signals and active_offers. Use AT MOST ONE number from deeper context (customer_aggregate, recent_conversation, peer_stats, digest) unless suggested_draft provides it. Provenance: when you use a number that is NOT in performance_30d, active_offers or trigger.payload (e.g. customer_aggregate, recent_conversation, peer_stats, digest), name its source in a few words ("your member stats show…", "as we discussed…", "peers in your category average…", "JIDA Oct 2026 reports…") so the reader can verify it.
9c. If the trigger is about a customer but FACTS has no "customer", never invent their name; describe them only by what trigger.payload says (tenure, goal, days away) and ask the merchant's approval to contact them.
10. Always include at least one of the merchant's OWN numbers (performance_30d, customer_aggregate, or a figure from recent_conversation) unless customer-facing.
11. Customer-facing (send_as=merchant_on_behalf): speak as the merchant's business to the customer, respect preferred slots, never mention magicpin/Vera.

Return ONLY JSON: {"body": str, "cta": one of ["binary_yes_no","open_ended","multi_choice_slot","binary_confirm_cancel","none"], "template_params": [3-5 short strings that fill the template], "rationale": "1-2 sentences: why this message now, which facts it anchors on, what it should achieve"}"""


async def _llm_compose(ctx: dict, facts: dict, base: dict) -> Optional[dict]:
    customer_facing = base["send_as"] == "merchant_on_behalf"
    user = (
        f"SEND_AS: {base['send_as']}\n"
        f"AUDIENCE: {'the customer ' + str(facts.get('customer', {}).get('name')) if customer_facing else 'the merchant owner'}\n"
        f"SALUTATION: {facts['merchant']['salutation'] if not customer_facing else facts.get('customer', {}).get('name')}\n"
        f"TRIGGER KIND: {ctx['trigger'].get('kind')}  (placeholder payload: {is_placeholder(ctx['trigger'])})\n"
        f"STYLE EXAMPLES for this category: {json.dumps((ctx['category'].get('voice') or {}).get('tone_examples', [])[:3], ensure_ascii=False)}\n"
        f"REFERENCE DRAFT (facts-safe; improve specificity, voice and compulsion, keep it factual):\n{base['body']}\n\n"
        f"FACTS:\n{json.dumps(facts, ensure_ascii=False, default=str, separators=(',', ':'))[:6000]}"
    )
    out = await llm.complete_json(SYSTEM, user, budget_s=max(1.0, float(os.getenv("TICK_BUDGET_S", "9")) - 1))
    if not out or not isinstance(out.get("body"), str):
        return None
    body = URL_RE.sub("", out["body"]).strip()
    if not body or len(body) > 1200 or re.search(r"[\u0900-\u0DFF]", body):  # non-Latin Indic script -> fallback
        return None
    taboo = [w.lower() for w in (ctx["category"].get("voice") or {}).get("vocab_taboo", [])]
    if any(w.split(" (")[0] in body.lower() for w in taboo):
        return None
    if unknown_numbers(body, facts, extra=_template_numbers(base)):
        return None
    cta = out.get("cta") if out.get("cta") in CTAS else base["cta"]
    params = out.get("template_params") if isinstance(out.get("template_params"), list) else base["template_params"]
    rationale = out.get("rationale") or base["rationale"]
    return _finalize(ctx, body, cta, str(rationale), [str(p) for p in params][:6], source="llm")


def _template_numbers(base: dict) -> set:
    from .facts import allowed_numbers
    return allowed_numbers(base["body"])


# ============================================================ finalize
def _finalize(ctx, body, cta, rationale, params, source) -> Dict[str, Any]:
    t, m = ctx["trigger"], ctx["merchant"]
    customer_facing = is_customer_facing(ctx)
    send_as = "merchant_on_behalf" if customer_facing else "vera"
    kind = t.get("kind") or "generic"
    body = re.sub(r"[ \t]+", " ", URL_RE.sub("", body)).strip()
    if (source == "template" and not customer_facing and _hinglish_ok(ctx) and cta == "binary_yes_no"
            and body.endswith("?") and "bol dijiye" not in body):
        body += " Bas YES bol dijiye."
    return {
        "merchant_id": m.get("merchant_id"),
        "customer_id": ctx["customer"].get("customer_id") if customer_facing else None,
        "send_as": send_as,
        "trigger_id": t.get("id"),
        "template_name": f"{'merchant' if customer_facing else 'vera'}_{kind}_v1",
        "template_params": params or [salutation(m, ctx["category"])],
        "body": body,
        "cta": cta if cta in CTAS else "open_ended",
        "suppression_key": t.get("suppression_key") or f"{kind}:{m.get('merchant_id')}",
        "rationale": f"{rationale} [{source}]",
    }


# ============================================================ helpers
_CAT_NOUN = {"dentists": "dental clinics", "salons": "salons", "restaurants": "restaurants", "gyms": "gyms", "pharmacies": "pharmacies"}


def peer_line(ctx, metric: str = "calls") -> str:
    """Social proof from category.peer_stats, e.g. 'similar salons nearby average 28 calls/month vs your 22'."""
    perf, peer = ctx["merchant"].get("performance") or {}, ctx["category"].get("peer_stats") or {}
    noun = _CAT_NOUN.get(ctx["category"].get("slug"), "businesses")
    if metric == "calls" and perf.get("calls") is not None and peer.get("avg_calls_30d"):
        return f"similar {noun} nearby average {peer['avg_calls_30d']} calls/month vs your {perf['calls']}"
    if metric == "views" and perf.get("views") and peer.get("avg_views_30d"):
        return f"similar {noun} nearby average {peer['avg_views_30d']:,} views/month vs your {perf['views']:,}"
    if metric == "ctr" and perf.get("ctr") and peer.get("avg_ctr"):
        return f"your profile converts {pct(perf['ctr'])} of views vs {pct(peer['avg_ctr'])} for similar {noun}"
    return ""


def _hinglish_ok(ctx) -> bool:
    code_mix = str((ctx["category"].get("voice") or {}).get("code_mix", ""))
    langs = ctx["merchant"].get("identity", {}).get("languages") or []
    return "hi" in langs and "hindi" in code_mix



def _P(ctx) -> dict:
    if is_placeholder(ctx["trigger"]):
        return {}
    return ctx["trigger"].get("payload") or {}


def _perf(ctx) -> dict:
    return ctx["merchant"].get("performance") or {}


def _peer(ctx) -> dict:
    return ctx["category"].get("peer_stats") or {}


def _sal(ctx) -> str:
    return salutation(ctx["merchant"], ctx["category"])


def _biz(ctx) -> str:
    return ctx["merchant"].get("identity", {}).get("name") or "your business"


def _offer_line(ctx) -> Tuple[str, str]:
    """(phrase, offer_title) — prefer merchant's live offer, else a catalog suggestion."""
    live = best_offer(ctx["merchant"], ctx["category"])
    if live:
        return f"your live offer ({live})", live
    cat = catalog_offer(ctx["category"])
    return (f"a starter offer like {cat}", cat) if cat else ("a simple starter offer", "")


def _signal(ctx, prefix: str) -> Optional[str]:
    for s in ctx["merchant"].get("signals") or []:
        if s.startswith(prefix):
            return s
    return None


def _fix_action(ctx) -> str:
    stale = _signal(ctx, "stale_posts")
    if stale:
        days = stale.split(":")[-1]
        return f"your last Google post was {days} ago — want me to draft 2 fresh posts for you to approve?"
    if not active_offers(ctx["merchant"]):
        _, offer = _offer_line(ctx)
        if offer:
            return f"you have no live offer right now — want me to put up \"{offer}\" today?"
    if ctx["merchant"].get("identity", {}).get("verified") is False:
        return "your Google profile is still unverified — want me to walk you through the 2-min verification?"
    return "want me to draft a fresh post + refresh your offer this week?"


def _months_since(iso: Optional[str]) -> Optional[int]:
    try:
        d = date.fromisoformat(iso[:10])
        today = date.today()
        return max(1, (today.year - d.year) * 12 + today.month - d.month)
    except Exception:
        return None


# ============================================================ merchant-facing templates
def _m_research(ctx):
    d = ctx.get("digest_item") or pick_digest(ctx["category"], ["research", "trend", "tech"])
    if not d:
        return _m_generic(ctx)
    seg = humanize(d.get("patient_segment", "")).replace("high risk", "high-risk")
    trial = f" ({d['trial_n']:,}-patient trial)" if d.get("trial_n") else ""
    body = f"{_sal(ctx)}, one from {d.get('source', 'this week')} worth your time: {d['title'].rstrip('.')}{trial}."
    if d.get("summary"):
        body += f" {first_sentence(d['summary'])}."
    agg = ctx["merchant"].get("customer_aggregate") or {}
    if seg and "high-risk" in seg and agg.get("high_risk_adult_count"):
        body += f" Directly relevant to the {agg['high_risk_adult_count']} high-risk adults in your patient base."
    elif seg:
        body += f" Most relevant if you see a lot of {seg}."
    body += " Want me to pull the 2-min abstract + draft a patient WhatsApp you can forward?"
    return body, "open_ended", f"Research digest anchored on {d.get('source')} ({d['id']}); tied to merchant's own cohort, low-friction offer to do the work.", [_sal(ctx), d["title"], d.get("source", "")]


def _m_regulation(ctx):
    p = _P(ctx)
    d = ctx.get("digest_item") or pick_digest(ctx["category"], ["compliance"])
    if not d:
        return _m_generic(ctx)
    dl = nice_date(p.get("deadline_iso"))
    body = f"{_sal(ctx)}, compliance heads-up: {d['title'].rstrip('.')} ({d.get('source', '')})."
    if dl and str(p.get("deadline_iso", ""))[:10] not in d["title"]:
        body += f" Effective {dl}."
    if d.get("summary"):
        body += f" {first_sentence(d['summary'])}."
    body += " Want a 3-point checklist to confirm your setup is compliant before the deadline?"
    return body, "binary_yes_no", f"Regulatory change with a hard date ({dl}); loss-aversion framing + concrete checklist offer.", [_sal(ctx), d["title"], dl or ""]


def _m_cde(ctx):
    p = _P(ctx)
    d = ctx.get("digest_item") or pick_digest(ctx["category"], ["cde"])
    if not d:
        return _m_generic(ctx)
    extra = []
    if p.get("credits"):
        extra.append(f"{p['credits']} CDE credits")
    if p.get("fee"):
        extra.append(humanize(p["fee"]))
    body = f"{_sal(ctx)}, {d['title'].rstrip('.')}" + (f" — {', '.join(extra)}" if extra else "") + ". "
    if d.get("summary"):
        body += first_sentence(d["summary"]) + ". "
    body += "Want me to block your seat?"
    return body, "binary_yes_no", "CDE/training opportunity from category digest; credits + fee make it concrete; single yes/no.", [_sal(ctx), d["title"]]


def _m_perf_dip(ctx):
    p, perf, peer = _P(ctx), _perf(ctx), _peer(ctx)
    metric = p.get("metric")
    delta = p.get("delta_pct")
    if metric is None:
        dl = perf.get("delta_7d") or {}
        cands = [(k.replace("_pct", ""), v) for k, v in dl.items() if isinstance(v, (int, float))]
        if cands:
            metric, delta = min(cands, key=lambda kv: kv[1])
    if delta is None or delta >= 0:
        return _m_generic(ctx)
    line = f"{_sal(ctx)}, your {metric} are down {pct(delta)} over the last 7 days"
    if metric == "calls" and perf.get("calls") is not None and peer.get("avg_calls_30d"):
        line += f" ({perf['calls']} calls in 30 days vs {peer['avg_calls_30d']} for similar {ctx['category'].get('slug')} nearby)"
    elif metric == "views" and perf.get("views") is not None and peer.get("avg_views_30d"):
        line += f" ({perf['views']:,} views in 30 days vs peer avg {peer['avg_views_30d']:,})"
    body = f"{line}. Quick fix: {_fix_action(ctx)}"
    return body, "binary_yes_no", f"Performance dip on {metric} ({pct(delta, True)}) vs peer baseline; loss-aversion + one concrete fix.", [_sal(ctx), str(metric), pct(delta)]


def _m_perf_spike(ctx):
    p, perf = _P(ctx), _perf(ctx)
    metric, delta = p.get("metric"), p.get("delta_pct")
    if metric is None:
        dl = perf.get("delta_7d") or {}
        cands = [(k.replace("_pct", ""), v) for k, v in dl.items() if isinstance(v, (int, float))]
        if cands:
            metric, delta = max(cands, key=lambda kv: kv[1])
    if delta is None or delta <= 0:
        return _m_generic(ctx)
    driver = humanize(p.get("likely_driver", ""))
    body = f"{_sal(ctx)}, good week — your {metric} are up {pct(delta)} in the last 7 days"
    body += f", most likely from your {driver}." if driver else "."
    body += " Want me to repeat what worked with one more post this week so the momentum holds?"
    return body, "binary_yes_no", f"Positive spike on {metric}; reinforce with a repeatable action while momentum is fresh.", [_sal(ctx), str(metric), pct(delta)]


def _m_seasonal_dip(ctx):
    p = _P(ctx)
    beats = ctx["category"].get("seasonal_beats") or []
    note = humanize(p.get("season_note", "")) or (beats[1]["note"] if len(beats) > 1 else "")
    body = f"{_sal(ctx)}, your {p.get('metric', 'views')} are down {pct(p.get('delta_pct'))} this week — that's the expected seasonal pattern ({note}), not something you did wrong."
    body += " Best move now is retention over acquisition: want me to draft a check-in message for your current members?"
    return body, "binary_yes_no", "Expected seasonal dip; reassure, then redirect effort to retention per category seasonal beat.", [_sal(ctx), note]


def _m_renewal(ctx):
    p, perf, sub = _P(ctx), _perf(ctx), ctx["merchant"].get("subscription") or {}
    days = p.get("days_remaining", sub.get("days_remaining"))
    plan = p.get("plan", sub.get("plan", "plan"))
    body = f"{_sal(ctx)}, your magicpin {plan} plan renews in {days} days."
    if perf.get("views"):
        body += f" Last 30 days it brought you {perf['views']:,} profile views and {perf.get('calls', 0)} calls"
        peer = _peer(ctx)
        ahead = peer.get("avg_calls_30d") and (perf.get("calls") or 0) >= peer["avg_calls_30d"]
        pl = peer_line(ctx, "calls") if ahead else ""  # only as proof of value, never to discourage renewal
        body += f" ({pl})." if pl else "."
    if p.get("renewal_amount"):
        body += f" Renewal is {inr(p['renewal_amount'])}."
    body += " Want me to renew now so your listing doesn't go dark?"
    return body, "binary_yes_no", "Renewal due; value recap from merchant's own 30-day numbers + loss-aversion (listing goes dark).", [_sal(ctx), str(plan), str(days)]


def _m_winback(ctx):
    p, sub = _P(ctx), ctx["merchant"].get("subscription") or {}
    days = p.get("days_since_expiry", sub.get("days_since_expiry"))
    body = f"{_sal(ctx)}, it's been {days} days since your magicpin plan lapsed."
    if p.get("perf_dip_pct"):
        body += f" Since then your profile activity is down {pct(p['perf_dip_pct'])}"
        if p.get("lapsed_customers_added_since_expiry"):
            body += f" and {p['lapsed_customers_added_since_expiry']} regulars have gone quiet"
        body += "."
    body += " Want me to reactivate and run a win-back message to those customers this week?"
    return body, "binary_yes_no", "Expired merchant win-back; quantified loss since expiry + concrete reactivation step.", [_sal(ctx), str(days)]


def _m_dormant(ctx):
    p, perf = _P(ctx), _perf(ctx)
    body = f"{_sal(ctx)}, quick check-in"
    if p.get("days_since_last_merchant_message"):
        body += f" — we haven't spoken in {p['days_since_last_merchant_message']} days"
    body += "."
    if perf.get("views"):
        body += f" Your profile still got {perf['views']:,} views in the last 30 days"
        if perf.get("calls") is not None:
            body += f" but only {perf['calls']} calls"
        body += "."
        pl = peer_line(ctx, "ctr")
        if pl:
            body += f" For context, {pl}."
    body += " Want me to share the one change that would convert more of those views?"
    return body, "binary_yes_no", "Dormant merchant; re-open with their own numbers and a curiosity hook.", [_sal(ctx)]


def _m_festival(ctx):
    p = _P(ctx)
    fest = p.get("festival")
    _, offer = _offer_line(ctx)
    if fest:
        when = nice_date(p.get("date"))
        body = f"{_sal(ctx)}, {fest} is on {when}" + (f" ({p['days_until']} days away)" if p.get("days_until") else "") + "."
    else:
        beats = ctx["category"].get("seasonal_beats") or []
        fb = next((b for b in beats if re.search(r"festiv|diwali|wedding", b.get("note", ""), re.I)), None)
        body = f"{_sal(ctx)}, festive season is the next big window" + (f" ({fb['month_range']}: {fb['note']})." if fb else ".")
    beats = ctx["category"].get("seasonal_beats") or []
    for b in beats:
        if fest and ("festival" in b.get("note", "").lower() or fest.lower() in b.get("note", "").lower()):
            body += f" In your category: {b['note']}."
            break
    body += f" Want me to set up {('a festive version of ' + offer) if offer else 'a festive offer'} and a post to go live 2 weeks before?"
    return body, "binary_yes_no", "Festival/season ahead; early planning nudge anchored on category seasonal pattern + offer.", [_sal(ctx), fest or "festive season"]


def _m_ipl(ctx):
    p = _P(ctx)
    t = p.get("match_time_iso")
    tm = ""
    if t:
        try:
            tm = datetime.fromisoformat(t).strftime("%-I:%M%p").lower()
        except Exception:
            tm = ""
    _, offer = _offer_line(ctx)
    body = f"{_sal(ctx)}, {p.get('match', 'IPL match')} tonight" + (f" at {tm}" if tm else "") + (f" ({p['venue']})" if p.get("venue") else "") + "."
    d = pick_digest(ctx["category"], ["seasonal"])
    if d and "ipl" in d.get("id", "").lower():
        body += f" {first_sentence(d.get('summary') or d['title'])}."
    body += f" Want me to push a match-night post with {offer or 'a combo offer'} by 5pm?"
    return body, "binary_yes_no", "Same-day IPL match; time-boxed opportunity with concrete post + offer.", [_sal(ctx), p.get("match", "")]


def _m_review_theme(ctx):
    p = _P(ctx)
    theme, n, quote = p.get("theme"), p.get("occurrences_30d"), p.get("common_quote")
    if not theme:
        neg = [r for r in ctx["merchant"].get("review_themes") or [] if r.get("sentiment") == "neg"]
        if neg:
            theme, n, quote = neg[0]["theme"], neg[0].get("occurrences_30d"), neg[0].get("common_quote")
    if not theme:
        return _m_generic(ctx)
    body = f"{_sal(ctx)}, a pattern in your recent reviews: \"{humanize(theme)}\" came up {n} times in 30 days"
    body += f" — e.g. \"{quote}\"." if quote else "."
    body += " Unanswered, these pull your rating down. Want me to draft a polite public reply + one fix you can announce?"
    return body, "binary_yes_no", "Emerging negative review theme; quote makes it real, reply draft is low-effort action.", [_sal(ctx), humanize(theme), str(n)]


def _m_milestone(ctx):
    p, perf, peer = _P(ctx), _perf(ctx), _peer(ctx)
    if p.get("metric"):
        metric, now, target = humanize(p["metric"]), p.get("value_now"), p.get("milestone_value")
        body = f"{_sal(ctx)}, you're at {now} {metric} — just {target - now} away from {target}." if isinstance(now, int) and isinstance(target, int) else f"{_sal(ctx)}, you've hit a {metric} milestone."
        body += " Want me to send a review request to your last 20 happy customers to cross it this week?"
        return body, "binary_yes_no", "Imminent milestone; goal-gradient effect + concrete push.", [_sal(ctx), metric, str(target)]
    views, avg = perf.get("views"), peer.get("avg_views_30d")
    if views and avg and views > avg:
        body = f"{_sal(ctx)}, nice — {views:,} profile views in 30 days, above the {avg:,} average for your category nearby. Want me to turn that attention into bookings with a pinned offer post?"
        return body, "binary_yes_no", "Milestone framed against peer average using merchant's own views.", [_sal(ctx), str(views)]
    return _m_generic(ctx)


_PRICE = re.compile(r"₹\s?([\d,]+)")


def _price(text: Optional[str]) -> Optional[int]:
    m = _PRICE.search(text or "")
    return int(m.group(1).replace(",", "")) if m else None


def plan_draft(ctx) -> Optional[Dict[str, Any]]:
    """A concrete, numbers-grounded package for active_planning_intent triggers.

    Every number is either copied from context or computed here from context, so
    the LLM may reuse them without tripping the anti-fabrication check.
    """
    t, m = ctx["trigger"], ctx["merchant"]
    if t.get("kind") != "active_planning_intent":
        return None
    p = _P(ctx)
    topic = humanize(p.get("intent_topic", "")) or "new package"
    words = set(re.split(r"[^a-z0-9]+", topic.lower()))
    hist = m.get("conversation_history") or []
    hist_text = " ".join(h.get("body") or "" for h in hist)
    live = active_offers(m)
    agg = m.get("customer_aggregate") or {}
    locality = (m.get("identity") or {}).get("locality")
    daily = re.search(r"(\d+)\s*orders?/day", hist_text)
    draft: Dict[str, Any] = {"topic": topic}

    if words & {"bulk", "corporate", "office", "catering"}:
        base_offer = next((o for o in live if _price(o) and words & set(re.split(r"[^a-z0-9]+", o.lower()))), None) \
            or next((o for o in live if _price(o)), None)
        base = _price(base_offer)
        if base:
            bulk = max(1, int(round(base * 0.9 / 10.0)) * 10 - 1)
            min_boxes = 20
            draft.update({
                "name": f"Corporate {topic.split()[-2].title() if len(topic.split()) > 1 else 'Bulk'} Box",
                "base_offer": base_offer, "retail_price": base, "bulk_price": bulk, "min_order": min_boxes,
                "order_value": bulk * min_boxes, "order_cutoff": "11am", "delivery_by": "1pm", "days": "weekdays",
                "current_daily_orders": int(daily.group(1)) if daily else None,
                "target_area": locality,
            })
            return draft
    proposal = next((h.get("body") for h in reversed(hist) if h.get("from") == "vera" and _price(h.get("body"))), None)
    if proposal:
        price = _price(proposal)
        batch = 12
        draft.update({"name": topic.title(), "proposal_from_chat": proposal, "price": price,
                      "batch_size": batch, "batch_revenue": price * batch,
                      "announce_to": agg.get("total_active_members") or agg.get("total_unique_ytd")})
        return draft
    if live:
        draft.update({"name": topic.title(), "anchor_offer": live[0], "price": _price(live[0])})
        return draft
    return draft


def _m_planning(ctx):
    d = plan_draft(ctx) or {}
    topic = d.get("topic", "your plan")
    agg = ctx["merchant"].get("customer_aggregate") or {}
    if d.get("bulk_price"):
        body = (f"{_sal(ctx)}, here's the {d['name']} draft: your {d['base_offer']} at "
                f"{inr(d['bulk_price'])}/box for {d['min_order']}+ boxes, order by {d['order_cutoff']} for "
                f"{d['delivery_by']} delivery, {d['days']} only. One office order = {inr(d['order_value'])}")
        if d.get("current_daily_orders"):
            body += f", on top of the {d['current_daily_orders']} thalis/day your weekday thali already averages"
        body += "."
        if d.get("target_area"):
            body += f" I'll pitch it to offices around {d['target_area']}."
        body += " Reply CONFIRM and it goes live today."
    elif d.get("proposal_from_chat"):
        sents = [x for x in re.split(r"(?<=[.!?])\s+", d["proposal_from_chat"]) if not x.rstrip().endswith("?")]
        plan = re.sub(r"^(great|good|nice|lovely)( idea)?\s*[—–-]+\s*", "", " ".join(sents), flags=re.I)
        body = f"{_sal(ctx)}, locking in the {d['name']} as we discussed: " + plan[:240].strip()
        body += f" A batch of {d['batch_size']} = {inr(d['batch_revenue'])}."
        if d.get("announce_to"):
            body += f" First announcement goes to your {d['announce_to']} members on record."
        body += " Reply CONFIRM and I'll publish the listing + WhatsApp invite today."
    elif d.get("anchor_offer"):
        body = (f"{_sal(ctx)}, here's the first cut for the {topic}: built on your {d['anchor_offer']} — fixed format, "
                "weekday start, launch post + WhatsApp to your regulars. Reply CONFIRM and I'll draft it for approval.")
    else:
        body = (f"{_sal(ctx)}, here's the first cut for the {topic}: a fixed-price package, a weekday start slot and a "
                "launch post + WhatsApp to your regulars. Reply CONFIRM and I'll draft it for approval.")
    return (body, "binary_confirm_cancel",
            "Merchant already asked for this; delivered a concrete priced package built from their own offer and order data, then one confirm step.",
            [_sal(ctx), d.get("name", topic)])


def _m_curious(ctx):
    perf = _perf(ctx)
    body = f"{_sal(ctx)}, quick one"
    if perf.get("views"):
        body += f" — {perf['views']:,} people viewed your profile in the last 30 days"
        dv = (perf.get("delta_7d") or {}).get("views_pct")
        if isinstance(dv, (int, float)) and dv > 0:
            body += f" (up {pct(dv)} this week)"
        body += ", so let's give them a reason to call."
    else:
        body += "."
    body += " Which service are customers asking for most this week? Reply with just the name and I'll turn it into a Google post + offer for you."
    return body, "open_ended", "Low-effort curiosity ask that yields fresh merchant data and a ready next action.", [_sal(ctx)]


def _m_supply(ctx):
    p = _P(ctx)
    d = ctx.get("digest_item") or pick_digest(ctx["category"], ["alert", "supply"])
    mol = p.get("molecule") or (d or {}).get("title", "")
    batches = ", ".join(p.get("affected_batches") or [])
    body = f"{_sal(ctx)}, urgent: {p.get('manufacturer', '')} recall on {mol}".replace("  ", " ")
    body += f" — batches {batches}." if batches else "."
    if d and d.get("summary"):
        body += f" {first_sentence(d['summary'])}."
    body += " Please check your shelf. Want me to draft a WhatsApp for customers who bought it?"
    return body, "binary_yes_no", "Safety recall; urgency + exact batch numbers + customer-protection action.", [_sal(ctx), mol, batches]


def _m_category_seasonal(ctx):
    p = _P(ctx)
    trends = [humanize(x) for x in (p.get("trends") or [])][:4]
    body = f"{_sal(ctx)}, {humanize(p.get('season', 'this season'))} demand shift in your area: " + ("; ".join(trends) if trends else "seasonal mix is changing") + "."
    if isinstance(p.get("shelf_action_recommended"), str):
        body += f" Suggested: {humanize(p['shelf_action_recommended'])}."
    body += " Want me to post a 'summer essentials in stock' update today?"
    return body, "binary_yes_no", "Category-wide seasonal demand data; concrete stocking + post action.", [_sal(ctx)]


def _m_gbp(ctx):
    p = _P(ctx)
    body = f"{_sal(ctx)}, your Google Business Profile is still unverified"
    if p.get("estimated_uplift_pct"):
        body += f" — verified listings typically see ~{pct(p['estimated_uplift_pct'])} more visibility"
    body += f". Verification is via {humanize(p.get('verification_path', 'postcard or phone call'))}. Want me to start it for you now?"
    return body, "binary_yes_no", "Unverified GBP; quantified uplift + one-step action.", [_sal(ctx)]


def _m_competitor(ctx):
    p, perf, peer = _P(ctx), _perf(ctx), _peer(ctx)
    if p.get("competitor_name"):
        body = f"{_sal(ctx)}, {p['competitor_name']} opened {p.get('distance_km')} km from you"
        if p.get("their_offer"):
            body += f" with \"{p['their_offer']}\""
        body += "."
        phrase, _ = _offer_line(ctx)
        body += f" Want me to sharpen {phrase} and push a post this week so you stay the first choice nearby?"
        return body, "binary_yes_no", "New competitor nearby with a concrete offer; defend with a specific counter-move.", [_sal(ctx), p["competitor_name"]]
    ctr, avg = perf.get("ctr"), peer.get("avg_ctr")
    body = f"{_sal(ctx)}, competition for {ctx['category'].get('slug')} in {ctx['merchant']['identity'].get('locality')} is picking up."
    if ctr and avg:
        body += f" Your profile converts {pct(ctr)} of views vs {pct(avg)} for peers."
    body += f" {_fix_action(ctx).capitalize()}"
    return body, "binary_yes_no", "Competitive pressure; merchant CTR vs peer benchmark + one concrete fix.", [_sal(ctx)]


def _m_customer_followup(ctx):
    """Customer-scoped trigger but customer context not available -> ask merchant to approve.
    Uses only what the trigger payload + merchant context say; never invents the customer's name."""
    p, kind, m = _P(ctx), ctx["trigger"].get("kind"), ctx["merchant"]
    agg = m.get("customer_aggregate") or {}
    if kind in ("customer_lapsed_hard", "customer_lapsed_soft") and p.get("days_since_last_visit"):
        who = "a member" if ctx["category"].get("slug") == "gyms" else "a regular customer"
        body = f"{_sal(ctx)}, {who}"
        if p.get("previous_membership_months"):
            body += f" who trained with you for {p['previous_membership_months']} months"
        if p.get("previous_focus"):
            body += f" ({humanize(p['previous_focus'])} focus)"
        body += f" hasn't been in for {p['days_since_last_visit']} days."
        if agg.get("monthly_churn_pct"):
            body += (f" Your member stats show {pct(agg['monthly_churn_pct'])} monthly churn, so winning back someone "
                     "who already trained with you beats finding a new member.")
        live = active_offers(m)
        body += " Want me to send them a personal comeback note from your number"
        body += f" with your {live[0]}?" if live else "?"
        return body, "binary_yes_no", ("Lapsed member with a known history (tenure, goal, days away); quantified churn makes "
                                       "the win-back worth it; merchant approves before we contact the customer."), [_sal(ctx)]
    what = {"recall_due": "is due for a recall visit", "customer_lapsed_soft": "hasn't visited in a while",
            "customer_lapsed_hard": "has lapsed", "appointment_tomorrow": "has an appointment tomorrow",
            "chronic_refill_due": "is due for a refill", "trial_followup": "finished a trial session",
            "wedding_package_followup": "is in their pre-wedding window"}.get(kind, "needs a follow-up")
    body = f"{_sal(ctx)}, one of your customers {what}"
    if p.get("due_date"):
        body += f" (due {nice_date(p['due_date'])})"
    slots = [s.get("label") for s in p.get("available_slots") or [] if s.get("label")]
    if slots:
        body += f". I can offer them {' or '.join(slots[:2])}"
    body += ". Want me to send the reminder from your number?"
    return body, "binary_yes_no", "Customer-scoped trigger without customer profile; ask merchant before contacting, no invented details.", [_sal(ctx), what]


def _m_generic(ctx):
    perf, peer = _perf(ctx), _peer(ctx)
    body = f"{_sal(ctx)}"
    if perf.get("views"):
        body += f", your profile had {perf['views']:,} views and {perf.get('calls', 0)} calls in the last 30 days"
        if peer.get("avg_calls_30d"):
            body += f" (peer avg: {peer['avg_calls_30d']} calls)"
        body += "."
    else:
        body += ","
    body += f" {_fix_action(ctx).capitalize()}"
    return body, "binary_yes_no", "Generic nudge grounded in merchant's own 30-day numbers + one concrete next step.", [_sal(ctx)]


MERCHANT_TEMPLATES = {
    "research_digest": _m_research, "regulation_change": _m_regulation, "cde_opportunity": _m_cde,
    "perf_dip": _m_perf_dip, "perf_spike": _m_perf_spike, "seasonal_perf_dip": _m_seasonal_dip,
    "renewal_due": _m_renewal, "winback_eligible": _m_winback, "dormant_with_vera": _m_dormant,
    "festival_upcoming": _m_festival, "ipl_match_today": _m_ipl, "review_theme_emerged": _m_review_theme,
    "milestone_reached": _m_milestone, "active_planning_intent": _m_planning, "curious_ask_due": _m_curious,
    "supply_alert": _m_supply, "category_seasonal": _m_category_seasonal, "gbp_unverified": _m_gbp,
    "competitor_opened": _m_competitor,
}


# ============================================================ customer-facing templates
def _cname(ctx) -> str:
    return (ctx["customer"].get("identity") or {}).get("name") or "there"


def _from(ctx) -> str:
    return _biz(ctx)


def _c_offer(ctx) -> Optional[str]:
    return best_offer(ctx["merchant"], ctx["category"])


def _c_recall(ctx):
    p, c = _P(ctx), ctx["customer"]
    rel = c.get("relationship") or {}
    months = _months_since(rel.get("last_visit"))
    hing = customer_hinglish(c)
    service = humanize(p.get("service_due", "")) or {"dentists": "next check-up", "gyms": "next session", "salons": "next appointment",
                                                      "pharmacies": "next refill", "restaurants": "next visit"}.get(ctx["category"].get("slug"), "next visit")
    body = f"Hi {_cname(ctx)}, {_from(ctx)} here."
    if rel.get("last_visit"):
        body += f" Your last visit was on {nice_date(rel['last_visit'])}, so your {service} is due"
        body += f" ({nice_date(p['due_date'])})." if p.get("due_date") else "."
    else:
        body += f" Your {service} is due."
    slots = [s.get("label") for s in p.get("available_slots") or [] if s.get("label")]
    offer = _c_offer(ctx)
    if slots:
        body += (" Apke liye slots ready hain: " if hing else " We've kept two slots for you: ")
        body += " or ".join(f"{i + 1}) {s}" for i, s in enumerate(slots[:2])) + "."
        if offer:
            body += f" {offer}."
        body += " Reply 1 or 2, or tell us a time that suits you."
        cta = "multi_choice_slot"
    else:
        if offer:
            body += f" Current offer: {offer}."
        body += " Reply YES and we'll book you in."
        cta = "binary_yes_no"
    return body, cta, f"Customer recall via merchant's number; honors language pref ({c.get('identity', {}).get('language_pref')}) and offers concrete slots.", [_cname(ctx), _from(ctx), service] + slots[:2]


def _c_appointment(ctx):
    p = _P(ctx)
    when = p.get("slot_label") or nice_date(p.get("appointment_iso")) or "tomorrow"
    if customer_hinglish(ctx["customer"]):
        body = f"Hi {_cname(ctx)}, {_from(ctx)} se reminder: aapka appointment {when} hai. Confirm karne ke liye YES reply karein (ya batayein kaunsa time better rahega)."
    else:
        body = f"Hi {_cname(ctx)}, reminder from {_from(ctx)}: your appointment is {when}. Reply YES to confirm (or tell us a time that suits you better)."
    return body, "binary_yes_no", "Appointment-tomorrow reminder; reduces no-shows with one-tap confirm.", [_cname(ctx), _from(ctx), when]


def _c_refill(ctx):
    p = _P(ctx)
    mols = ", ".join(p.get("molecule_list") or [])
    runout = nice_date(p.get("stock_runs_out_iso"))
    body = f"Namaste {_cname(ctx)} ji, {_from(ctx)} here." if customer_hinglish(ctx["customer"]) else f"Hi {_cname(ctx)}, {_from(ctx)} here."
    if mols:
        body += f" Your monthly medicines ({mols}) are due for refill" + (f" — current stock runs out around {runout}." if runout else ".")
    else:
        body += " Your regular refill is due."
    body += " Reply YES and we'll keep them ready" + (" / deliver to your saved address." if (p.get("delivery_address_saved") or (ctx["customer"].get("preferences") or {}).get("delivery_address")) else ".")
    return body, "binary_yes_no", "Chronic refill due; prevents a missed dose with a one-tap reorder.", [_cname(ctx), _from(ctx), mols]


def _c_lapsed(ctx):
    p, c = _P(ctx), ctx["customer"]
    rel = c.get("relationship") or {}
    prefs = c.get("preferences") or {}
    focus = humanize(p.get("previous_focus") or prefs.get("training_focus") or "")
    body = f"Hi {_cname(ctx)}, it's {_from(ctx)}."
    if p.get("days_since_last_visit"):
        body += f" It's been {p['days_since_last_visit']} days since your last session"
    elif rel.get("last_visit"):
        body += f" We haven't seen you since {nice_date(rel['last_visit'])}"
    else:
        body += " It's been a while"
    if rel.get("visits_total") and (p.get("previous_membership_months") or focus):
        body += f" — you put in {rel['visits_total']} visits"
        if p.get("previous_membership_months"):
            body += f" over {p['previous_membership_months']} months"
        if focus:
            body += f" on your {focus} goal"
        body += ", and that progress is worth keeping."
    else:
        body += "."
    offer = _c_offer(ctx)
    if offer:
        body += f" Restart with {offer}."
    slot = humanize(prefs.get("preferred_slots", ""))
    if customer_hinglish(c):
        body += f" Is hafte aapke liye {slot} slot hold kar dein? YES reply karein." if slot else " Is hafte aapke liye ek slot hold kar dein? YES reply karein."
    else:
        body += f" Shall we hold a {slot} slot for you this week? Reply YES." if slot else " Shall we hold a slot for you this week? Reply YES."
    return body, "binary_yes_no", ("Lapsed-customer win-back from the merchant's number: cites their own visit history and goal "
                                   "(loss aversion), restart offer, and their preferred slot to cut friction."), [_cname(ctx), _from(ctx)]


def _c_trial(ctx):
    p = _P(ctx)
    opts = [o.get("label") for o in p.get("next_session_options") or [] if o.get("label")]
    hing = customer_hinglish(ctx["customer"])
    body = f"Hi {_cname(ctx)}, thanks for trying a session at {_from(ctx)}"
    body += f" on {nice_date(p['trial_date'])}!" if p.get("trial_date") else "!"
    if opts:
        body += (f" Agla session: {opts[0]}. Book karne ke liye YES reply karein." if hing else f" Next session: {opts[0]}. Reply YES to book it.")
    else:
        body += " Reply YES and we'll book your next session."
    return body, "binary_yes_no", "Trial follow-up while intent is fresh; one concrete next slot.", [_cname(ctx), _from(ctx)] + opts[:1]


def _c_wedding(ctx):
    p = _P(ctx)
    body = f"Hi {_cname(ctx)}, {_from(ctx)} here 💐"
    if p.get("days_to_wedding"):
        body += f" {p['days_to_wedding']} days to your wedding"
        body += f" ({nice_date(p['wedding_date'])})!" if p.get("wedding_date") else "!"
    if p.get("next_step_window_open"):
        body += f" This is the right window to start your {humanize(p['next_step_window_open'])}."
    body += " Want us to block your first session?"
    return body, "binary_yes_no", "Bridal timeline follow-up; time-anchored next step.", [_cname(ctx), _from(ctx)]


def _c_generic(ctx):
    body = f"Hi {_cname(ctx)}, {_from(ctx)} here. It's been a while — want us to hold a slot for you this week? Reply YES."
    return body, "binary_yes_no", "Generic customer re-engagement.", [_cname(ctx), _from(ctx)]


CUSTOMER_TEMPLATES = {
    "recall_due": _c_recall, "appointment_tomorrow": _c_appointment, "chronic_refill_due": _c_refill,
    "customer_lapsed_soft": _c_lapsed, "customer_lapsed_hard": _c_lapsed, "trial_followup": _c_trial,
    "wedding_package_followup": _c_wedding,
}
