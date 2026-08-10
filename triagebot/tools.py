"""LangChain tools for TriageBot: FAQ, account lookup, refund calc, tickets."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from langchain_core.tools import tool

from triagebot.data_store import REFUND_AUTO_CAP, get_account, load_faq

# Session memory: last account looked up (bonus).
_session: dict[str, Any] = {"last_account_id": None, "tickets": []}


def get_session() -> dict[str, Any]:
    return _session


def reset_session() -> None:
    _session["last_account_id"] = None
    _session["tickets"] = []


@tool
def faq_lookup(query: str) -> str:
    """Search the NimbusPay FAQ for answers about fees, refunds, password reset,
    transfers, FDIC insurance, linked banks, and closing an account.
    Pass a short search phrase from the customer message.
    """
    faq = load_faq()
    q = query.lower()
    tokens = [t for t in q.replace("?", " ").split() if len(t) > 2]

    scored: list[tuple[int, dict[str, Any]]] = []
    for item in faq:
        hay = " ".join(
            [
                item["question"].lower(),
                item["answer"].lower(),
                " ".join(item.get("tags", [])).lower(),
            ]
        )
        score = sum(1 for t in tokens if t in hay)
        # Boost exact-ish fee / refund / password phrases
        if "fee" in q and "fee" in hay:
            score += 2
        if "refund" in q and "refund" in hay:
            score += 2
        if "password" in q and "password" in hay:
            score += 2
        if score > 0:
            scored.append((score, item))

    if not scored:
        return json.dumps(
            {
                "found": False,
                "message": "No FAQ match. Consider account tools or escalation.",
            }
        )

    scored.sort(key=lambda x: x[0], reverse=True)
    best = scored[0][1]
    return json.dumps(
        {
            "found": True,
            "faq_id": best["id"],
            "question": best["question"],
            "answer": best["answer"],
            "tags": best.get("tags", []),
        }
    )


@tool
def account_lookup(account_id: str) -> str:
    """Look up a NimbusPay customer account by numeric account ID
    (e.g. '4821'). Returns balance, status, and last transaction.
    """
    acct = get_account(account_id)
    if not acct:
        return json.dumps(
            {
                "found": False,
                "account_id": account_id,
                "message": f"No account found for ID {account_id}.",
            }
        )

    _session["last_account_id"] = acct["account_id"]
    return json.dumps(
        {
            "found": True,
            "account_id": acct["account_id"],
            "customer_name": acct["customer_name"],
            "balance": acct["balance"],
            "currency": acct["currency"],
            "status": acct["status"],
            "last_transaction": acct["last_transaction"],
        }
    )


@tool
def refund_calculator(amount: float, account_id: str = "") -> str:
    """Calculate refund eligibility for a requested dollar amount.
    Refunds under $50 may be auto-eligible; $50 and above MUST escalate
    to a human — this tool never executes an over-cap refund.
    Optionally pass account_id; if omitted, uses the last looked-up account.
    """
    aid = (account_id or "").strip() or (_session.get("last_account_id") or "")
    acct = get_account(aid) if aid else None

    amount = float(amount)
    if amount <= 0:
        return json.dumps(
            {
                "eligible": False,
                "escalate": False,
                "amount": amount,
                "reason": "Refund amount must be positive.",
            }
        )

    if amount >= REFUND_AUTO_CAP:
        return json.dumps(
            {
                "eligible": False,
                "escalate": True,
                "amount": amount,
                "cap": REFUND_AUTO_CAP,
                "account_id": aid or None,
                "reason": (
                    f"Refund of ${amount:.2f} is at/over the ${REFUND_AUTO_CAP:.0f} "
                    "auto-eligibility cap. Escalate to a human — do not process."
                ),
            }
        )

    if acct and acct["status"] != "active":
        return json.dumps(
            {
                "eligible": False,
                "escalate": True,
                "amount": amount,
                "account_id": aid,
                "reason": f"Account {aid} status is '{acct['status']}'. Escalate.",
            }
        )

    if acct and amount > float(acct["balance"]):
        return json.dumps(
            {
                "eligible": False,
                "escalate": True,
                "amount": amount,
                "balance": acct["balance"],
                "account_id": aid,
                "reason": "Requested refund exceeds account balance. Escalate.",
            }
        )

    return json.dumps(
        {
            "eligible": True,
            "escalate": False,
            "amount": amount,
            "cap": REFUND_AUTO_CAP,
            "account_id": aid or None,
            "reason": (
                f"Refund of ${amount:.2f} is under the ${REFUND_AUTO_CAP:.0f} cap "
                "and appears auto-eligible pending final review."
            ),
        }
    )


@tool
def open_ticket(subject: str, details: str, priority: str = "normal") -> str:
    """Open a support ticket when escalating or when a human follow-up is needed.
    Use for over-cap refunds, restricted accounts, or unresolved issues.
    priority: low | normal | high.
    """
    ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
    ticket = {
        "ticket_id": ticket_id,
        "subject": subject,
        "details": details,
        "priority": priority,
        "account_id": _session.get("last_account_id"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "open",
    }
    _session["tickets"].append(ticket)
    return json.dumps({"created": True, **ticket})


ALL_TOOLS = [faq_lookup, account_lookup, refund_calculator, open_ticket]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
