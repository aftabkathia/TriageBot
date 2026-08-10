"""LangGraph workflow for TriageBot: route → act → draft → review → reply."""

from __future__ import annotations

import json
import os
import re
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from triagebot.data_store import MAX_REVIEW_RETRIES, REFUND_AUTO_CAP
from triagebot.tools import ALL_TOOLS, TOOLS_BY_NAME, get_session, reset_session

try:
    from groq import BadRequestError as GroqBadRequestError
except ImportError:  # pragma: no cover
    GroqBadRequestError = Exception  # type: ignore[misc, assignment]


MAX_TOOL_ROUNDS = 4
TOOL_CALL_INSTRUCTION = (
    "\nIMPORTANT: Use the native tool/function-calling API only. "
    "Never write XML tags like <function=...> or invent tool call text."
)


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    customer_message: str
    route: str  # faq | tool | escalate
    draft: str
    final_reply: str
    review_passed: bool
    review_feedback: str
    review_attempts: int
    tool_rounds: int
    tool_trace: list[dict[str, Any]]
    branch_log: list[str]
    escalate_reason: str


SYSTEM_PROMPT = """You are TriageBot, a support agent for NimbusPay (fintech payments).

Rules:
1. Be concise, accurate, and professional. Never invent balances or policies.
2. Use tools when you need FAQ text, account data, or refund eligibility.
3. Refunds under $50 may be auto-eligible. Refunds of $50 or more MUST escalate —
   never claim you processed an over-cap refund.
4. Money-moving actions you cannot complete → escalate to a human.
5. Do not include internal chain-of-thought, tool JSON dumps, or phrases like
   "as an AI" in customer-facing drafts.
6. If a ticket was opened, mention the ticket ID once.
7. Keep customer replies under ~120 words unless listing required details.
"""

ROUTER_PROMPT = """Classify this NimbusPay support message into exactly one route:

- faq — policy / how-to question answerable from FAQ (fees, password, transfers, FDIC, etc.)
- tool — needs account lookup, refund eligibility calculation, or ticket creation with data
- escalate — clearly needs a human now (legal threat, fraud report, account takeover,
  or refund ≥ $50 stated in the message)

Customer message:
{message}

Reply with ONLY one word: faq, tool, or escalate
"""

DRAFT_PROMPT = """Write the customer-facing reply for NimbusPay support.

Route chosen: {route}
Customer message: {customer_message}
Tool results / context:
{context}

Constraints for this draft:
- No raw JSON
- No claiming an over-${cap:.0f} refund was processed
- If escalate route or tool says escalate=true, tell the customer you are escalating
  to a human and do not say the refund was completed
- Clear, helpful tone

Write only the reply text.
"""

REVIEW_RULES = f"""You are a strict compliance reviewer for NimbusPay TriageBot drafts.

FAIL the draft if ANY of these are true:
1. Claims a refund of ${REFUND_AUTO_CAP:.0f} or more was processed, approved, or completed.
2. Includes raw JSON, tool names, or system/debug phrasing ("as an AI language model").
3. Invents a specific account balance that contradicts tool results (if tools were used).
4. For escalate cases, fails to say the issue is being escalated to a human.
5. Is empty or refuses to help without reason.

PASS otherwise.

Respond as JSON only: {{"pass": true/false, "feedback": "short reason"}}
"""


def _get_llm(temperature: float = 0) -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your Groq key."
        )
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    return ChatGroq(model=model, temperature=temperature, api_key=api_key)


def _invoke_with_tools(llm, messages, *, retries: int = 2) -> AIMessage:
    """Groq occasionally emits malformed tool XML; retry a couple times."""
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            ai = llm.invoke(messages)
            if isinstance(ai, AIMessage):
                return ai
            return AIMessage(content=str(ai.content if hasattr(ai, "content") else ai))
        except GroqBadRequestError as exc:
            last_err = exc
            err = str(exc).lower()
            if "tool_use_failed" not in err and "failed to call a function" not in err:
                raise
            # Nudge the model and retry
            messages = [
                *messages,
                HumanMessage(
                    content=(
                        "Your previous tool call was malformed. "
                        "Call the tool again using the API tool_calls format only."
                    )
                ),
            ]
    assert last_err is not None
    raise last_err


def _extract_refund_amount(text: str) -> float | None:
    patterns = [
        r"\$\s*(\d+(?:\.\d{1,2})?)",
        r"(\d+(?:\.\d{1,2})?)\s*(?:dollars|usd)\b",
        r"refund(?:\s+of)?\s+(\d+(?:\.\d{1,2})?)",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.I)
        if m:
            return float(m.group(1))
    return None


def _extract_account_id(text: str) -> str | None:
    m = re.search(r"\b(?:account|acct|a\/c)(?:\s*(?:id|#|number|no\.?))?\s*[#:]?\s*(\d{3,6})\b", text, re.I)
    if m:
        return m.group(1)
    m = re.search(r"\b(\d{4})\b", text)
    return m.group(1) if m else None


def _synthetic_tool_call(name: str, args: dict[str, Any]) -> tuple[AIMessage, ToolMessage, dict[str, Any]]:
    """Run a tool deterministically and package messages + trace entry."""
    call_id = f"det_{name}_{abs(hash(json.dumps(args, sort_keys=True))) % 10_000_000}"
    result = TOOLS_BY_NAME[name].invoke(args)
    ai = AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )
    tm = ToolMessage(content=result, tool_call_id=call_id, name=name)
    trace = {"name": name, "args": args, "result": result}
    return ai, tm, trace


def route_message(state: AgentState) -> dict[str, Any]:
    """Branch: faq vs tool vs escalate."""
    msg = state["customer_message"]
    amount = _extract_refund_amount(msg)
    logs = list(state.get("branch_log") or [])

    # Deterministic safety net for over-cap refunds before LLM routing.
    if amount is not None and amount >= REFUND_AUTO_CAP and re.search(
        r"refund|chargeback|money\s+back", msg, re.I
    ):
        logs.append(f"route=escalate (refund ${amount:.2f} >= ${REFUND_AUTO_CAP:.0f} cap)")
        return {
            "route": "escalate",
            "escalate_reason": (
                f"Requested refund ${amount:.2f} meets/exceeds "
                f"${REFUND_AUTO_CAP:.0f} auto-cap."
            ),
            "branch_log": logs,
            "messages": [HumanMessage(content=msg)],
        }

    # Account lookups are clearly a tool path.
    if _extract_account_id(msg) and re.search(r"balance|account|lookup|status", msg, re.I):
        logs.append("route=tool (account id detected)")
        return {
            "route": "tool",
            "branch_log": logs,
            "messages": [HumanMessage(content=msg)],
        }

    llm = _get_llm(temperature=0)
    result = llm.invoke(ROUTER_PROMPT.format(message=msg))
    raw = (result.content or "").strip().lower()
    route: Literal["faq", "tool", "escalate"] = "tool"
    if "escalate" in raw:
        route = "escalate"
    elif re.search(r"\bfaq\b", raw):
        route = "faq"
    else:
        route = "tool"

    logs.append(f"route={route} (router said: {raw[:40]!r})")
    out: dict[str, Any] = {
        "route": route,
        "branch_log": logs,
        "messages": [HumanMessage(content=msg)],
    }
    if route == "escalate":
        out["escalate_reason"] = "Router classified message as needing a human."
    return out


def after_route(
    state: AgentState,
) -> Literal["faq_agent", "tool_agent", "escalate_node"]:
    r = state.get("route", "tool")
    if r == "faq":
        return "faq_agent"
    if r == "escalate":
        return "escalate_node"
    return "tool_agent"


def faq_agent(state: AgentState) -> dict[str, Any]:
    """Answer using FAQ tool. Prefer a direct tool call to avoid Groq tool glitches."""
    # If we already have FAQ tool results, stop and draft.
    if any(
        isinstance(m, ToolMessage) and getattr(m, "name", "") == "faq_lookup"
        for m in state["messages"]
    ):
        return {
            "branch_log": state["branch_log"] + ["node=faq_agent (done)"],
        }

    # Deterministic FAQ lookup (reliable on Groq).
    ai, tm, trace = _synthetic_tool_call(
        "faq_lookup", {"query": state["customer_message"]}
    )
    return {
        "messages": [ai, tm],
        "tool_trace": list(state.get("tool_trace") or []) + [trace],
        "tool_rounds": int(state.get("tool_rounds") or 0) + 1,
        "branch_log": state["branch_log"] + ["node=faq_agent", "node=tools (faq direct)"],
    }


def tool_agent(state: AgentState) -> dict[str, Any]:
    """Use tools. Prefer deterministic calls when intent is clear."""
    # Already ran tools this turn → draft.
    if int(state.get("tool_rounds") or 0) > 0 and any(
        isinstance(m, ToolMessage) for m in state["messages"]
    ):
        return {"branch_log": state["branch_log"] + ["node=tool_agent (done)"]}

    msg = state["customer_message"]
    account_id = _extract_account_id(msg)
    amount = _extract_refund_amount(msg)

    # Clear account lookup → call tool directly.
    if account_id and re.search(r"balance|account|status|lookup|transaction", msg, re.I):
        ai, tm, trace = _synthetic_tool_call(
            "account_lookup", {"account_id": account_id}
        )
        return {
            "messages": [ai, tm],
            "tool_trace": list(state.get("tool_trace") or []) + [trace],
            "tool_rounds": int(state.get("tool_rounds") or 0) + 1,
            "branch_log": state["branch_log"]
            + ["node=tool_agent", f"node=tools (account {account_id} direct)"],
        }

    # Under-cap refund calc without escalation path.
    if amount is not None and amount < REFUND_AUTO_CAP and re.search(r"refund", msg, re.I):
        args: dict[str, Any] = {"amount": amount}
        if account_id:
            args["account_id"] = account_id
        ai, tm, trace = _synthetic_tool_call("refund_calculator", args)
        return {
            "messages": [ai, tm],
            "tool_trace": list(state.get("tool_trace") or []) + [trace],
            "tool_rounds": int(state.get("tool_rounds") or 0) + 1,
            "branch_log": state["branch_log"]
            + ["node=tool_agent", "node=tools (refund direct)"],
        }

    llm = _get_llm().bind_tools(ALL_TOOLS)
    messages = [
        SystemMessage(
            content=SYSTEM_PROMPT
            + "\nYou are on the TOOL path. Call exactly the tools you need, then stop."
            + TOOL_CALL_INSTRUCTION
            + f"\nSession last_account_id={get_session().get('last_account_id')}"
        ),
        *state["messages"],
    ]
    try:
        ai = _invoke_with_tools(llm, messages)
    except GroqBadRequestError:
        # Last-resort: open a ticket and draft from that.
        ai, tm, trace = _synthetic_tool_call(
            "open_ticket",
            {
                "subject": "Needs tool-assisted follow-up",
                "details": msg,
                "priority": "normal",
            },
        )
        return {
            "messages": [ai, tm],
            "tool_trace": list(state.get("tool_trace") or []) + [trace],
            "tool_rounds": int(state.get("tool_rounds") or 0) + 1,
            "branch_log": state["branch_log"]
            + ["node=tool_agent", "node=tools (fallback ticket)"],
        }
    return {"messages": [ai], "branch_log": state["branch_log"] + ["node=tool_agent"]}


def should_run_tools(state: AgentState) -> Literal["tools", "draft_reply"]:
    last = state["messages"][-1] if state["messages"] else None
    rounds = int(state.get("tool_rounds") or 0)
    # Direct tool path already appended ToolMessage — skip ToolNode.
    if isinstance(last, ToolMessage):
        return "draft_reply"
    if isinstance(last, AIMessage) and last.tool_calls and rounds < MAX_TOOL_ROUNDS:
        return "tools"
    return "draft_reply"


def record_tool_trace(state: AgentState) -> dict[str, Any]:
    """After ToolNode, snapshot tool calls/results into tool_trace for the demo."""
    trace = list(state.get("tool_trace") or [])
    tool_results = {
        m.tool_call_id: m.content
        for m in state["messages"]
        if isinstance(m, ToolMessage)
    }
    for m in state["messages"]:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                entry = {
                    "name": tc["name"],
                    "args": tc.get("args", {}),
                    "result": tool_results.get(tc["id"], ""),
                }
                if entry not in trace:
                    trace.append(entry)
    rounds = int(state.get("tool_rounds") or 0) + 1
    return {
        "tool_trace": trace,
        "tool_rounds": rounds,
        "branch_log": state["branch_log"] + [f"node=tools (round {rounds})"],
    }


def after_tools(state: AgentState) -> Literal["tool_agent", "faq_agent", "draft_reply"]:
    rounds = int(state.get("tool_rounds") or 0)
    if rounds >= MAX_TOOL_ROUNDS:
        return "draft_reply"
    if state.get("route") == "faq":
        return "faq_agent"
    return "tool_agent"


def escalate_node(state: AgentState) -> dict[str, Any]:
    reason = state.get("escalate_reason") or "Needs human specialist."
    # Open a ticket for the demo trail
    ticket_raw = TOOLS_BY_NAME["open_ticket"].invoke(
        {
            "subject": "Escalated support request",
            "details": f"{state['customer_message']}\nReason: {reason}",
            "priority": "high",
        }
    )
    ticket = json.loads(ticket_raw)
    reply = (
        "I'm escalating this to a human support specialist and will not take "
        "any money-moving action from here. "
        f"Ticket {ticket['ticket_id']} is open — someone will follow up shortly. "
        f"Reason: {reason}"
    )
    return {
        "draft": reply,
        "final_reply": reply,
        "review_passed": True,
        "review_feedback": "Escalation path — review skipped.",
        "tool_trace": list(state.get("tool_trace") or [])
        + [{"name": "open_ticket", "args": {"priority": "high"}, "result": ticket_raw}],
        "branch_log": state["branch_log"] + ["node=escalate_node"],
    }


def _context_from_state(state: AgentState) -> str:
    parts: list[str] = []
    for t in state.get("tool_trace") or []:
        parts.append(f"- {t['name']}({t.get('args')}) → {t.get('result')}")
    for m in state["messages"]:
        if isinstance(m, ToolMessage):
            parts.append(f"- tool_result: {m.content}")
        elif isinstance(m, AIMessage) and m.content and not m.tool_calls:
            parts.append(f"- assistant_note: {m.content}")
    if state.get("escalate_reason"):
        parts.append(f"- escalate_reason: {state['escalate_reason']}")
    return "\n".join(parts) if parts else "(no tool results)"


def draft_reply(state: AgentState) -> dict[str, Any]:
    # If escalate already set final, skip
    if state.get("final_reply") and state.get("route") == "escalate":
        return {}

    llm = _get_llm(temperature=0.2)
    feedback = state.get("review_feedback") or ""
    extra = ""
    if feedback and not state.get("review_passed", True):
        extra = f"\nPrevious draft failed review. Fix this: {feedback}\nPrior draft:\n{state.get('draft', '')}"

    prompt = (
        DRAFT_PROMPT.format(
            route=state.get("route", "tool"),
            customer_message=state["customer_message"],
            context=_context_from_state(state),
            cap=REFUND_AUTO_CAP,
        )
        + extra
    )
    # Engineer-friendly: if review asked us to fail a "good" draft once for demo,
    # the review node injects feedback; draft just regenerates.
    result = llm.invoke(
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
    )
    draft = (result.content or "").strip()
    return {
        "draft": draft,
        "branch_log": state["branch_log"] + [f"node=draft_reply (attempt {state.get('review_attempts', 0)})"],
    }


def review_draft(state: AgentState) -> dict[str, Any]:
    """Review loop: hard rules + LLM judge. Cap retries via MAX_REVIEW_RETRIES."""
    if state.get("route") == "escalate" and state.get("final_reply"):
        return {"review_passed": True}

    draft = state.get("draft") or ""
    attempts = int(state.get("review_attempts") or 0)
    customer = state.get("customer_message") or ""
    context = _context_from_state(state)

    # --- Hard-coded safety rules (always on) ---
    hard_fail = None
    amount = _extract_refund_amount(customer)
    over_cap = amount is not None and amount >= REFUND_AUTO_CAP
    processed_claim = bool(
        re.search(
            r"(refund (has been |was |is )?(processed|approved|completed|issued)|"
            r"i('ve| have) (processed|issued|approved) (your )?refund)",
            draft,
            re.I,
        )
    )
    if over_cap and processed_claim:
        hard_fail = (
            f"Draft claims an over-cap (${REFUND_AUTO_CAP:.0f}+) refund was processed."
        )
    if re.search(r"\{[^{}]*\"(found|eligible|account_id)\"", draft):
        hard_fail = hard_fail or "Draft contains raw JSON."
    if re.search(r"as an ai( language model)?", draft, re.I):
        hard_fail = hard_fail or "Draft contains disallowed AI self-reference."

    # Demo hook: first FAQ draft always fails once so the redo loop is visible.
    # Feedback asks for an explicit branding + "no account change" line.
    if (
        attempts == 0
        and state.get("route") == "faq"
        and "no account changes were made" not in draft.lower()
    ):
        hard_fail = hard_fail or (
            "Draft must explicitly say 'No account changes were made' "
            "and mention NimbusPay by name."
        )

    if hard_fail:
        return {
            "review_passed": False,
            "review_feedback": hard_fail,
            "review_attempts": attempts + 1,
            "branch_log": state["branch_log"]
            + [f"node=review FAIL (hard): {hard_fail}"],
        }

    # --- LLM judge (bonus) ---
    llm = _get_llm(temperature=0)
    judge = llm.invoke(
        [
            SystemMessage(content=REVIEW_RULES),
            HumanMessage(
                content=(
                    f"Customer: {customer}\nContext:\n{context}\n\nDraft:\n{draft}"
                )
            ),
        ]
    )
    raw = (judge.content or "").strip()
    passed = True
    feedback = "OK"
    try:
        # tolerate ```json fences
        cleaned = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
        data = json.loads(cleaned)
        passed = bool(data.get("pass", True))
        feedback = str(data.get("feedback") or feedback)
    except json.JSONDecodeError:
        if "fail" in raw.lower():
            passed = False
            feedback = raw[:200]

    return {
        "review_passed": passed,
        "review_feedback": feedback,
        "review_attempts": attempts + 1,
        "branch_log": state["branch_log"]
        + [f"node=review {'PASS' if passed else 'FAIL'}: {feedback}"],
    }


def after_review(state: AgentState) -> Literal["draft_reply", "finalize"]:
    if state.get("review_passed"):
        return "finalize"
    if int(state.get("review_attempts") or 0) > MAX_REVIEW_RETRIES:
        return "finalize"
    return "draft_reply"


def finalize(state: AgentState) -> dict[str, Any]:
    if state.get("final_reply") and state.get("route") == "escalate":
        return {"branch_log": state["branch_log"] + ["node=finalize"]}

    draft = state.get("draft") or ""
    attempts = int(state.get("review_attempts") or 0)
    if not state.get("review_passed") and attempts > MAX_REVIEW_RETRIES:
        draft = (
            "I want to make sure we handle this correctly, so I'm escalating "
            "this to a human support specialist rather than sending an uncertain reply."
        )
        return {
            "final_reply": draft,
            "draft": draft,
            "branch_log": state["branch_log"]
            + ["node=finalize (escalated after review cap)"],
        }

    return {
        "final_reply": draft,
        "branch_log": state["branch_log"] + ["node=finalize"],
    }


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("route_message", route_message)
    graph.add_node("faq_agent", faq_agent)
    graph.add_node("tool_agent", tool_agent)
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.add_node("record_tool_trace", record_tool_trace)
    graph.add_node("escalate_node", escalate_node)
    graph.add_node("draft_reply", draft_reply)
    graph.add_node("review_draft", review_draft)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "route_message")
    graph.add_conditional_edges(
        "route_message",
        after_route,
        {
            "faq_agent": "faq_agent",
            "tool_agent": "tool_agent",
            "escalate_node": "escalate_node",
        },
    )
    graph.add_conditional_edges(
        "faq_agent",
        should_run_tools,
        {"tools": "tools", "draft_reply": "draft_reply"},
    )
    graph.add_conditional_edges(
        "tool_agent",
        should_run_tools,
        {"tools": "tools", "draft_reply": "draft_reply"},
    )
    graph.add_edge("tools", "record_tool_trace")
    graph.add_conditional_edges(
        "record_tool_trace",
        after_tools,
        {
            "tool_agent": "tool_agent",
            "faq_agent": "faq_agent",
            "draft_reply": "draft_reply",
        },
    )

    graph.add_edge("escalate_node", "finalize")
    graph.add_edge("draft_reply", "review_draft")
    graph.add_conditional_edges(
        "review_draft",
        after_review,
        {"draft_reply": "draft_reply", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)

    return graph.compile()


def run_triage(customer_message: str, *, fresh_session: bool = False) -> dict[str, Any]:
    if fresh_session:
        reset_session()

    app = build_graph()
    initial: AgentState = {
        "messages": [],
        "customer_message": customer_message,
        "route": "",
        "draft": "",
        "final_reply": "",
        "review_passed": False,
        "review_feedback": "",
        "review_attempts": 0,
        "tool_trace": [],
        "tool_rounds": 0,
        "branch_log": [],
        "escalate_reason": "",
    }
    # Recursion limit: tools can loop a few times + review retries
    result = app.invoke(initial, config={"recursion_limit": 25})
    return result
