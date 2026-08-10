# TriageBot — Self-Reviewing Support Agent for NimbusPay

LangChain + LangGraph support agent that routes each customer message to **FAQ**, **tools**, or **human escalation**, then **reviews its own draft** and redos it if a rule fails.

## Quick start

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env
# Edit .env and set GROQ_API_KEY (https://console.groq.com/keys)

python main.py                 # interactive CLI
python main.py --demo          # FAQ + tool + escalate demo
python main.py -m "Why was I charged a $2 fee?"
python main.py --demo --stream # stream final replies (bonus)
```

## What it does

| Requirement | How TriageBot meets it |
|---|---|
| ≥3 tools | `faq_lookup`, `account_lookup`, `refund_calculator` (+ bonus `open_ticket`) |
| Branch | Router node → `faq` / `tool` / `escalate` |
| Loop | `draft_reply` → `review_draft` → redo if fail (capped at 2 retries) |
| Escalate | Refunds ≥ $50 never auto-execute; return escalate-to-human |
| CLI | `main.py` |
| API keys | `.env` only (`GROQ_API_KEY`) |

### Synthetic data

- `data/faq.json` — 8 FAQ pairs (fees, refunds, password, transfers, …)
- `data/accounts.json` — 5 mock accounts (try account `4821`)
- Refund auto-cap: **$50** (`REFUND_AUTO_CAP` in `triagebot/data_store.py`)

### Demo messages

```text
Why was I charged a $2 fee?          → FAQ path + review redo once
What's the balance on account 4821?  → tool path (account_lookup)
I want a $120 refund.                → escalate (over cap)
```

## Architecture (LangGraph)

```text
                    ┌──────────────┐
                    │ route_message│
                    └──────┬───────┘
           faq / tool / escalate
         ┌─────────┼──────────┐
         ▼         ▼          ▼
   faq_agent  tool_agent  escalate_node
         │         │          │
         └────┬────┘          │
              ▼               │
      (tool_calls?)           │
         yes│  no             │
            ▼   │             │
         tools  │             │
            │   │             │
            ▼   │             │
   record_tool_trace          │
            │   │             │
            └───┴──► draft_reply
                         │
                         ▼
                   review_draft
                    │       │
              fail │       │ pass / retry cap
              (redo)       ▼
                    │   finalize → END
                    └──► draft_reply
```

**Why both frameworks?**

- **LangChain** — Groq chat model (`ChatGroq`), prompts, and tool definitions (`@tool`).
- **LangGraph** — explicit state, the FAQ/tool/escalate **branch**, the tool cycle, and the draft→review **redo loop** with a hard retry cap.
- Default model: `llama-3.3-70b-versatile` (override with `GROQ_MODEL`).

## Project layout

```text
TriageBot/
  main.py                 # CLI
  requirements.txt
  .env.example
  data/
    faq.json
    accounts.json
  triagebot/
    data_store.py         # loaders + refund cap + retry cap
    tools.py              # LangChain tools + session memory
    graph.py              # LangGraph workflow
```

## Bonuses included

- 4th tool: `open_ticket` (used on escalation)
- Session memory: last account looked up
- LLM judge on drafts (plus hard safety rules)
- `--stream` token-style streaming of the final reply

## Notes

- Never auto-executes an over-cap refund.
- Review loop capped by `MAX_REVIEW_RETRIES` (default 2).
- Synthetic data only — no real accounts.
