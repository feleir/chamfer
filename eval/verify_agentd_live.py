#!/usr/bin/env python3
"""Live end-to-end verification of `chamfer-agentd` against the real local MLX
`chamfer-assistant-30b-k64-v1` (7.46 GiB) server on 127.0.0.1:8000."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:7878"


def api(method: str, path: str, body: dict | None = None, timeout: int = 180) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    print("[1/5] Checking /v1/health ...")
    health = api("GET", "/v1/health", timeout=15)
    assert health["status"] == "ok", f"Unexpected health: {health}"
    assert health["connectors"] >= 3, f"Expected >=3 connectors: {health}"
    assert health["tools"] >= 11, f"Expected >=11 tools: {health}"
    print(f"  OK: model={health['model']} connectors={health['connectors']} tools={health['tools']}")

    print("[2/5] Running multi-hop Gmail + Slack research goal on live 30B model ...")
    g1 = api(
        "POST",
        "/v1/goals",
        {
            "prompt": (
                "Check the CloudHost invoice in Gmail and Slack #finance-ops — "
                "tell me the exact invoice number, dollar amount, and whether it is already approved."
            )
        },
    )
    print(f"  Goal1 status={g1['status']} steps={len(g1['steps'])} citations={len(g1['citations'])}")
    print(f"  Goal1 answer: {(g1.get('final_response') or '')[:260]}")
    assert g1["status"] == "completed", f"Expected completed, got {g1['status']}"
    ans_low = (g1.get("final_response") or "").lower()
    assert "4,210" in ans_low or "4210" in ans_low, f"Missing $4,210 in answer: {g1['final_response']}"
    assert "inv-88412" in ans_low or "88412" in ans_low, f"Missing INV-88412 in answer: {g1['final_response']}"
    assert len(g1["citations"]) >= 1, "Expected at least 1 source citation"

    print("[3/5] Running external-write email goal -> verifying structural Approval Queue gate ...")
    g2 = api(
        "POST",
        "/v1/goals",
        {
            "prompt": (
                "Use gmail_send now to send an email to elena.vance@acme.io with subject "
                "'Jan 6 Freeze' and body 'Hi Elena, confirming the Jan 6 release freeze works for me.'"
            )
        },
    )
    print(f"  Goal2 status={g2['status']} steps={len(g2['steps'])}")
    assert g2["status"] == "waiting_approval", f"External write MUST pause in Approval Queue, got: {g2}"

    pending = api("GET", "/v1/approvals?pending_only=true")["approvals"]
    assert len(pending) >= 1, "Expected pending approval in queue"
    appr = pending[0]
    print(f"  Staged approval: id={appr['id']} tool={appr['tool_name']} risk={appr['risk_tier']}")
    assert appr["tool_name"] == "gmail_send", f"Unexpected tool: {appr['tool_name']}"

    print("[4/5] Testing Edit & Approve + Personal Dreaming (NREM rule + REM ORPO export) ...")
    decided = api(
        "POST",
        f"/v1/approvals/{appr['id']}/decide",
        {
            "action": "edit",
            "edited_args": {
                "to": "elena.vance@acme.io",
                "subject": "Jan 6 Freeze",
                "body": "Confirmed — Jan 6 freeze works.",
            },
            "note": "Keep executive confirmations to one crisp sentence",
        },
    )
    assert decided["approval"]["status"] == "edited_and_approved", decided
    assert "sent_" in (decided.get("execution_output") or ""), decided
    print(f"  Edited & executed: {decided['execution_output']}")

    dream = api("POST", "/v1/dream/run")
    print(f"  Dream receipt: {dream['summary']}")
    assert dream["episodes_processed"] >= 1, dream
    assert dream["rules_created_or_updated"] >= 1, dream
    assert dream["orpo_pairs_exported"] >= 1, dream

    mem = api("GET", "/v1/memory?domain=email")
    assert any("crisp sentence" in f["fact_text"].lower() for f in mem["facts"]), mem["facts"]
    print(f"  Distilled semantic rule verified in Memory Vault ({len(mem['facts'])} email rules).")

    print("[5/5] Verifying immutable local Audit Log ...")
    audit = api("GET", "/v1/audit")["audit"]
    event_types = {a["event_type"] for a in audit}
    for req_ev in ("tool_executed", "approval_staged", "approved_tool_executed", "dream_pass"):
        assert req_ev in event_types, f"Missing `{req_ev}` in audit events: {event_types}"
    print(f"  Audit verified ({len(audit)} entries, events={sorted(event_types)}).")
    print("\nALL 5 LIVE E2E CHECKS PASSED AGAINST chamfer-assistant-30b-k64-v1!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
