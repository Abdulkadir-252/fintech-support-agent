"""A small rule-based stand-in for Claude, used only when no API credentials are set.

It lets anyone try the app without an API key. It recognises a few common questions in English
and Turkish and answers them with the SAME tools as the real agent, so the safety rules in
tools.py (own data only, freezing needs confirmation) apply here too. It does not understand
free text the way Claude does, and the page says so.
"""

import json
import re
from typing import Any

from app.agent import AgentResult, ToolCallRecord
from app.tools import ToolContext, run_tool

DEMO_MODEL = "demo-rules"
# Below this BM25 score a help article is probably about something else.
MIN_ARTICLE_SCORE = 2.0

# Checked in order: the first intent with a matching word wins.
_INTENTS: list[tuple[str, str]] = [
    ("ticket", r"\bticket\b|\bhuman\b|real person|\bagent\b|temsilci|müşteri hizmet|destek talebi|talep (aç|oluştur)"),
    ("suspicious", r"suspicious|fraud|unknown (payment|merchant|transaction)|(don'?t|do not|didn'?t|did not) (recogni[sz]e|make)|şüpheli|tanımıyorum|dolandır|ben yapmadım"),
    ("freeze", r"\b(lost|stolen|freeze|missing)\b.*\bcards?\b|\bcards?\b.*\b(lost|stolen|missing|freeze)\b|kart\w*.*(kayb|kayıp|çal[ıi]|dondur)|(kayb|kayıp|çal[ıi]|dondur).*kart"),
    ("pending", r"\bpending\b|not arrived|hasn'?t arrived|still waiting|bekle(yen|mede|niyor)|ulaşmadı|gelmedi"),
    ("balance", r"\bbalances?\b|how much money|bakiye|ne kadar param|hesab\w* ne kadar"),
    ("transactions", r"\btransactions\b|recent (payments|activity)|\bspen[dt]\b|statement|hesap hareket|son işlem|işlemlerim|harcama"),
    ("card_status", r"\bcard\b.*\b(status|active|frozen)\b|\b(is|are) my cards?\b|kart\w*.*(durum|aktif|donmuş)"),
    ("greeting", r"^\s*(hi|hello|hey|merhaba|selam|good (morning|evening|afternoon)|günaydın|iyi günler)\b[\s!.,]*$"),
    ("thanks", r"^\s*(thanks|thank you|teşekkür\w*|sağ ?ol)\b.{0,20}$"),
]
_TURKISH = re.compile(r"[ğışçöü]|\b(merhaba|selam|kart\w*|bakiye\w*|param|neden|nerede|hesab\w*|kaybettim|para)\b")


def _lower(text: str) -> str:
    # str.lower() turns "I" into "i" but leaves a combining dot behind for the Turkish "İ".
    return text.replace("İ", "i").lower()


def detect_intent(text: str) -> str:
    lowered = _lower(text)
    return next((name for name, pattern in _INTENTS if re.search(pattern, lowered)), "help")


def is_turkish(text: str) -> bool:
    return bool(_TURKISH.search(_lower(text)))


def _content_text(content: Any) -> str:
    return content if isinstance(content, str) else ""


class DemoAgent:
    """Same interface as SupportAgent.run()."""

    def run(self, messages: list[dict[str, Any]], ctx: ToolContext) -> AgentResult:
        records: list[ToolCallRecord] = []

        def call(name: str, **tool_input: Any) -> dict[str, Any]:
            outcome = run_tool(name, tool_input, ctx)
            records.append(ToolCallRecord(name, tool_input, outcome.content, outcome.is_error))
            return {} if outcome.is_error else json.loads(outcome.content)

        question = _content_text(messages[-1]["content"])
        earlier = [_content_text(m["content"]) for m in messages[:-1] if m["role"] == "user"]
        intent = detect_intent(question)
        reply = getattr(self, f"_{intent}")(call, question, earlier, is_turkish(question))
        messages.append({"role": "assistant", "content": reply})
        return AgentResult(reply, "end_turn", records, DEMO_MODEL)

    # ------------------------------------------------------------ one method per intent

    def _greeting(self, call, question, earlier, tr):
        if tr:
            return "Merhaba! Bakiyeniz, son işlemleriniz, bekleyen transferler veya kartınız hakkında yardımcı olabilirim."
        return "Hello! I can help with your balance, recent transactions, pending transfers or your card."

    def _thanks(self, call, question, earlier, tr):
        return "Rica ederim! Başka bir sorunuz var mı?" if tr else "You're welcome! Is there anything else I can help with?"

    def _balance(self, call, question, earlier, tr):
        kinds = {"cash": "Nakit", "investment": "Yatırım"} if tr else {"cash": "Cash", "investment": "Investment"}
        accounts = call("get_account_balances").get("accounts", [])
        lines = [f"{kinds.get(a['kind'], a['kind'])}: {float(a['balance']):,.2f} {a['currency']}" for a in accounts]
        return ("Hesap bakiyeleriniz:\n" if tr else "Here are your balances:\n") + "\n".join(lines)

    def _transactions(self, call, question, earlier, tr):
        rows = call("list_recent_transactions", limit=5, status="any").get("transactions", [])
        if not rows:
            return "Henüz işleminiz yok." if tr else "You have no transactions yet."
        return ("Son işlemleriniz:\n" if tr else "Your latest transactions:\n") + "\n".join(map(self._line, rows))

    def _pending(self, call, question, earlier, tr):
        rows = call("list_recent_transactions", limit=5, status="pending").get("transactions", [])
        if not rows:
            return "Bekleyen bir işleminiz görünmüyor." if tr else "I don't see any pending transactions on your account."
        listed = "\n".join(map(self._line, rows))
        call("search_help_center", query="pending transactions")
        if tr:
            return f"Bekleyen işleminiz:\n{listed}\n\nÇoğu işlem bir iş günü içinde tamamlanır. İki iş gününü geçtiyse \"destek talebi aç\" yazın, ekibimiz incelesin."
        return f"This is still pending:\n{listed}\n\nMost complete within one business day. If it has been more than two, type \"open a ticket\" and our team will trace it."

    def _card_status(self, call, question, earlier, tr):
        words = {"active": "aktif", "frozen": "dondurulmuş"} if tr else {}
        cards = call("get_card_status").get("cards", [])
        template = "{last4} ile biten kartınız {status}." if tr else "Your card ending in {last4} is {status}."
        return "\n".join(template.format(last4=c["last4"], status=words.get(c["status"], c["status"])) for c in cards)

    def _freeze(self, call, question, earlier, tr):
        cards = call("get_card_status").get("cards", [])
        named = [c for c in cards if c["last4"] in question]
        active = [c for c in (named or cards) if c["status"] == "active"]
        if not active:
            return "Kartınız zaten dondurulmuş, yani ödeme yapılamaz. Yeni kart için \"destek talebi aç\" yazın." if tr else "Your card is already frozen, so nobody can pay with it. For a replacement, type \"open a ticket\"."
        for card in active:
            call("request_card_freeze", card_last4=card["last4"])
        ending = ", ".join(c["last4"] for c in active)
        if tr:
            return f"{ending} ile biten kartınız için dondurma isteği oluşturdum. Kart HENÜZ dondurulmadı: tamamlamak için aşağıdaki Confirm düğmesine basın."
        return f"I've prepared a freeze for your card ending in {ending}. It is NOT frozen yet: press Confirm below to finish. For a replacement card, type \"open a ticket\"."

    def _suspicious(self, call, question, earlier, tr):
        rows = call("list_recent_transactions", limit=5, status="any").get("transactions", [])
        listed = "\n".join(map(self._line, rows))
        if tr:
            return f"Son işlemleriniz:\n{listed}\n\nTanımadığınız bir işlem varsa önce \"kartımı dondur\", sonra \"destek talebi aç\" yazın."
        return f"These are your latest transactions:\n{listed}\n\nIf you don't recognise one, type \"freeze my card\" first, then \"open a ticket\" so our team can investigate."

    def _ticket(self, call, question, earlier, tr):
        # "Open a ticket" says nothing about the problem, so describe it with what was asked before.
        topic = next((q for q in reversed(earlier) if detect_intent(q) not in ("ticket", "greeting", "thanks")), question)
        category = {"suspicious": "fraud", "freeze": "card", "card_status": "card", "pending": "transfer"}.get(detect_intent(topic), "other")
        ticket = call("create_support_ticket", category=category, summary=topic)
        number = ticket.get("ticket_id")
        return f"{number} numaralı destek talebinizi açtım. Ekibimizden biri sizinle iletişime geçecek." if tr else f"I've opened ticket #{number} for you. Someone from our team will get back to you."

    def _help(self, call, question, earlier, tr):
        hits = call("search_help_center", query=question).get("results", [])
        if hits and hits[0]["score"] >= MIN_ARTICLE_SCORE:
            return ("Yardım merkezimizden (İngilizce):\n" if tr else "From our help center:\n") + hits[0]["text"]
        if tr:
            return "Bunun cevabını yardım merkezinde bulamadım. \"Destek talebi aç\" yazarsanız ekibimiz yardımcı olur."
        return "I couldn't find that in our help center. Type \"open a ticket\" and someone from our team will help."

    @staticmethod
    def _line(t: dict[str, Any]) -> str:
        status = "" if t["status"] == "completed" else f" ({t['status']})"
        return f"{t['date']}  {t['description']}  {float(t['amount']):+,.2f} {t['currency']}{status}"
