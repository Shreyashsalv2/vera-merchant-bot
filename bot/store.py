"""In-memory, versioned context store + resolver that joins the 4 context scopes.

Join graph:
    trigger.merchant_id  -> merchant
    merchant.category_slug -> category
    trigger.customer_id  -> customer            (customer-scoped triggers only)
    trigger.payload.{top_item_id|digest_item_id|alert_id} -> category.digest[].id
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Optional, Tuple

SCOPES = ("category", "merchant", "customer", "trigger")
DIGEST_REF_KEYS = ("top_item_id", "digest_item_id", "alert_id")


class ContextStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: Dict[Tuple[str, str], Dict[str, Any]] = {}

    # ---- writes -------------------------------------------------------
    def put(self, scope: str, context_id: str, version: int, payload: dict) -> Tuple[bool, Optional[int]]:
        """Returns (accepted, current_version_if_rejected).

        Same-or-lower version => rejected as stale (idempotent no-op).
        Higher version => atomic replace.
        """
        key = (scope, context_id)
        with self._lock:
            cur = self._data.get(key)
            if cur is not None and cur["version"] >= version:
                return False, cur["version"]
            self._data[key] = {"version": version, "payload": payload}
            return True, None

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    # ---- reads --------------------------------------------------------
    def get(self, scope: str, context_id: Optional[str]) -> Optional[dict]:
        if not context_id:
            return None
        entry = self._data.get((scope, context_id))
        return entry["payload"] if entry else None

    def version(self, scope: str, context_id: str) -> Optional[int]:
        entry = self._data.get((scope, context_id))
        return entry["version"] if entry else None

    def counts(self) -> Dict[str, int]:
        out = {s: 0 for s in SCOPES}
        with self._lock:
            for (scope, _) in self._data:
                out[scope] = out.get(scope, 0) + 1
        return out

    def customers_for(self, merchant_id: str) -> list:
        with self._lock:
            return [e["payload"] for (s, _), e in self._data.items()
                    if s == "customer" and e["payload"].get("merchant_id") == merchant_id]

    # ---- join ---------------------------------------------------------
    def resolve(self, trigger_id: str) -> Optional[dict]:
        """Join trigger -> merchant -> category (+ customer, digest item).

        Returns None if the trigger or its merchant/category is missing:
        we never compose against context we were not given.
        """
        trigger = self.get("trigger", trigger_id)
        if not trigger:
            return None
        merchant = self.get("merchant", trigger.get("merchant_id"))
        if not merchant:
            return None
        category = self.get("category", merchant.get("category_slug"))
        if not category:
            return None
        customer = self.get("customer", trigger.get("customer_id"))
        return {
            "trigger": trigger,
            "merchant": merchant,
            "category": category,
            "customer": customer,  # may be None even for customer-scoped triggers
            "digest_item": find_digest_item(category, trigger),
        }


def find_digest_item(category: dict, trigger: dict) -> Optional[dict]:
    payload = trigger.get("payload") or {}
    digest = category.get("digest") or []
    for k in DIGEST_REF_KEYS:
        ref = payload.get(k)
        if ref:
            for item in digest:
                if item.get("id") == ref:
                    return item
    return None


def merchant_in_scope(category: dict, trigger: dict) -> bool:
    """festival triggers list category_relevance; respect it if present."""
    rel = (trigger.get("payload") or {}).get("category_relevance")
    if rel and category.get("slug") not in rel:
        return False
    return True
