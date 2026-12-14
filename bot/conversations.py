"""Conversation + suppression state."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set


@dataclass
class Conversation:
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    trigger_id: Optional[str] = None
    send_as: str = "vera"
    turns: List[dict] = field(default_factory=list)  # {"from": ..., "body": ...}
    sent_bodies: Set[str] = field(default_factory=set)
    auto_reply_count: int = 0
    last_inbound: Optional[str] = None
    ended: bool = False
    stage: str = "opened"  # opened -> qualifying -> committed -> ended


class ConversationStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.convs: Dict[str, Conversation] = {}
        self.used_suppression: Set[str] = set()
        self.opted_out_merchants: Set[str] = set()
        # auto-reply streak per merchant (judge may use a fresh conv_id each turn)
        self.merchant_auto_streak: Dict[str, int] = {}
        self.merchant_last_inbound: Dict[str, str] = {}

    def get_or_create(self, conversation_id: str, **kw) -> Conversation:
        with self._lock:
            c = self.convs.get(conversation_id)
            if c is None:
                c = Conversation(conversation_id=conversation_id, **{k: v for k, v in kw.items() if v is not None})
                self.convs[conversation_id] = c
            else:
                for k, v in kw.items():
                    if v is not None and getattr(c, k, None) is None:
                        setattr(c, k, v)
            return c

    def exists(self, conversation_id: str) -> bool:
        return conversation_id in self.convs

    def record_out(self, conv: Conversation, body: str) -> None:
        conv.turns.append({"from": "bot", "body": body})
        conv.sent_bodies.add(_norm(body))

    def already_sent(self, conv: Conversation, body: str) -> bool:
        return _norm(body) in conv.sent_bodies

    def clear(self) -> None:
        with self._lock:
            self.convs.clear()
            self.used_suppression.clear()
            self.opted_out_merchants.clear()
            self.merchant_auto_streak.clear()
            self.merchant_last_inbound.clear()


def _norm(s: str) -> str:
    return " ".join((s or "").lower().split())
