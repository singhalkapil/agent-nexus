"""Zero-key offline quickstart demo for Agent Nexus.

Runs the FastAPI gateway via TestClient (no external API keys or network required),
demonstrating agent discovery, ModelCascadeRouter cost optimization, and live SSE streaming.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from agent_nexus.api.main import app
from agent_nexus.engine.cascade_router import ModelCascadeRouter


def main() -> None:
    print("=" * 68)
    print(" AGENT NEXUS — ZERO-KEY OFFLINE QUICKSTART DEMO")
    print("=" * 68)

    # 1. Model Cascade Router (SLM vs Frontier cost optimization)
    simple_prompt = "Check shipment SHP-101 status."
    complex_prompt = "Run multi-agent debate and consensus verification on this plan."
    for label, prompt in [("Simple", simple_prompt), ("Complex", complex_prompt)]:
        decision = ModelCascadeRouter.route(prompt)
        print(
            f"[CascadeRouter | {label}] tier={decision.tier.value} model={decision.selected_model} "
            f"savings={decision.savings_vs_frontier_percent}% | {decision.routing_rationale}"
        )

    # 2. FastAPI Gateway & Registered Agents
    client = TestClient(app)
    resp = client.get("/api/v1/agents")
    resp.raise_for_status()
    agents = resp.json()
    print(f"\n[Gateway] Registered Agents ({len(agents)}):")
    for a in agents:
        print(f"  - {a.get('agent_id')}: {a.get('name')} ({a.get('description', '')[:60]}...)")

    # 3. Offline SSE Execution Stream
    print("\n[SSE Stream] Executing freight-reroute-agent offline...")
    with client.stream(
        "POST",
        "/api/v1/execute",
        json={"agent_id": "freight-reroute-agent", "prompt": "Check route USGAL to Dallas"},
    ) as stream:
        for line in stream.iter_lines():
            if line.startswith("data: "):
                payload = json.loads(line[6:])
                print(f"  EVENT={payload.get('event_type')} node={payload.get('node_name', '-')}")
    print("\nDemo complete! Zero API keys required.")


if __name__ == "__main__":
    main()
