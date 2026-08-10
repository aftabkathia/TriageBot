"""NimbusPay synthetic data loaders and refund policy constants."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Refunds under this amount may be auto-eligible; at/over this amount → escalate.
REFUND_AUTO_CAP = 50.0

# Self-review redo loop must not spin forever.
MAX_REVIEW_RETRIES = 2


def load_faq() -> list[dict[str, Any]]:
    with open(DATA_DIR / "faq.json", encoding="utf-8") as f:
        return json.load(f)


def load_accounts() -> list[dict[str, Any]]:
    with open(DATA_DIR / "accounts.json", encoding="utf-8") as f:
        return json.load(f)


def get_account(account_id: str) -> dict[str, Any] | None:
    aid = str(account_id).strip()
    for acct in load_accounts():
        if acct["account_id"] == aid:
            return acct
    return None
