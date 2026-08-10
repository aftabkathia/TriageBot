#!/usr/bin/env python3
"""TriageBot CLI - type a customer message, get a self-reviewed reply."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from dotenv import load_dotenv

# Windows consoles often default to cp1252; force UTF-8 for demo output.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()


def _print_header(title: str) -> None:
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def _stream_text(text: str, delay: float = 0.012) -> None:
    for ch in text:
        print(ch, end="", flush=True)
        time.sleep(delay)
    print()


def format_result(result: dict, *, stream: bool = False) -> None:
    _print_header("BRANCH / PATH")
    for line in result.get("branch_log") or []:
        print(f"  - {line}")
    print(f"  -> chosen route: {result.get('route')}")

    _print_header("TOOL CALLS")
    trace = result.get("tool_trace") or []
    if not trace:
        print("  (none)")
    for i, t in enumerate(trace, 1):
        print(f"  [{i}] {t.get('name')}  args={json.dumps(t.get('args') or {})}")
        raw = t.get("result") or ""
        try:
            pretty = json.dumps(json.loads(raw), indent=4)
        except (json.JSONDecodeError, TypeError):
            pretty = str(raw)
        for line in pretty.splitlines():
            print(f"      {line}")

    _print_header("REVIEW LOOP")
    print(f"  attempts : {result.get('review_attempts')}")
    print(f"  passed   : {result.get('review_passed')}")
    print(f"  feedback : {result.get('review_feedback')}")
    if result.get("draft") and result.get("draft") != result.get("final_reply"):
        print("  prior draft (before redo):")
        print(f"    {result.get('draft')[:300]}")

    _print_header("FINAL REPLY")
    reply = result.get("final_reply") or result.get("draft") or ""
    if stream:
        _stream_text(reply)
    else:
        print(reply)
    print()


def run_once(message: str, *, stream: bool = False, fresh: bool = False) -> dict:
    from triagebot.graph import run_triage

    print(f"\nCustomer: {message}")
    result = run_triage(message, fresh_session=fresh)
    format_result(result, stream=stream)
    return result


def interactive(*, stream: bool = False) -> None:
    print("TriageBot - NimbusPay support agent")
    print("Commands: /quit  /demo  /session")
    print("Tip: try fee questions, account 4821, or a $120 refund.\n")
    fresh = True
    while True:
        try:
            msg = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not msg:
            continue
        if msg.lower() in {"/quit", "/exit", "quit", "exit"}:
            break
        if msg.lower() == "/demo":
            run_demo(stream=stream)
            fresh = True
            continue
        if msg.lower() == "/session":
            from triagebot.tools import get_session

            print(json.dumps(get_session(), indent=2, default=str))
            continue
        run_once(msg, stream=stream, fresh=fresh)
        fresh = False


def run_demo(*, stream: bool = False) -> None:
    """Two-minute demo script covering branch, tools, review loop, escalation."""
    cases = [
        ("FAQ + review loop", "Why was I charged a $2 fee?"),
        ("Tool path (account lookup)", "What's the balance on account 4821?"),
        ("Escalation (over-cap refund)", "I want a $120 refund."),
    ]
    _print_header("DEMO RUN")
    for title, msg in cases:
        print(f"\n>>> Scenario: {title}")
        run_once(msg, stream=stream, fresh=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TriageBot CLI for NimbusPay")
    parser.add_argument("-m", "--message", help="Single customer message to process")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the fixed demo scenarios (FAQ, tool, escalate)",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream the final reply token-by-token (bonus)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw result JSON instead of the pretty CLI view",
    )
    args = parser.parse_args(argv)

    if not os.getenv("GROQ_API_KEY"):
        print(
            "ERROR: GROQ_API_KEY is not set.\n"
            "Copy .env.example to .env and add your Groq API key.",
            file=sys.stderr,
        )
        return 1

    if args.demo:
        if args.json:
            from triagebot.graph import run_triage

            for msg in [
                "Why was I charged a $2 fee?",
                "What's the balance on account 4821?",
                "I want a $120 refund.",
            ]:
                print(json.dumps(run_triage(msg, fresh_session=True), default=str, indent=2))
        else:
            run_demo(stream=args.stream)
        return 0

    if args.message:
        result = run_once(args.message, stream=args.stream, fresh=True)
        if args.json:
            print(json.dumps(result, default=str, indent=2))
        return 0

    interactive(stream=args.stream)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
