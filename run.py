import argparse
import json
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from core.graph import app
from core.security import normalize_variant_id
from core.state import DebateState

# Use override=True so `.env` edits are picked up in existing shells.
load_dotenv(override=True)


def _build_initial_state(variant_id: str) -> DebateState:
    return DebateState(
        variant_id=variant_id,
        api_payload={},
        debate_history=[],
        turn_count=0,
        retry_count={"proponent": 0, "skeptic": 0},
        runtime_errors=[],
        final_verdict={},
    )


def _validate_api_key() -> bool:
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key:
        print("FATAL: GROQ_API_KEY is missing from the environment.")
        return False
    if not api_key.startswith("gsk_"):
        print("FATAL: GROQ_API_KEY appears invalid (expected prefix 'gsk_').")
        return False
    return True


def _validate_groq_connection() -> bool:
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    try:
        llm = ChatGroq(model=model, temperature=0.0)
        llm.invoke("Reply with OK only.")
        return True
    except Exception as exc:
        lowered = str(exc).lower()
        if "invalid_api_key" in lowered or "invalid api key" in lowered:
            print("FATAL: GROQ auth failed: API key is invalid or expired.")
        elif "model" in lowered and ("not found" in lowered or "does not exist" in lowered):
            print(f"FATAL: GROQ model '{model}' is unavailable for this key.")
        else:
            print("FATAL: GROQ connectivity check failed. Verify key, model, and network.")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SNPDebate from the command line.")
    parser.add_argument("--variant-id", default="rs80357065", help="Variant ID (rsID or HGVS).")
    args = parser.parse_args()

    try:
        variant_id = normalize_variant_id(args.variant_id)
    except ValueError as exc:
        print(f"FATAL: {exc}")
        return

    if not _validate_api_key():
        return
    if not _validate_groq_connection():
        return

    initial_state = _build_initial_state(variant_id)

    print("INITIATING SNPDEBATE")
    print(f"Target variant: {variant_id}")
    print("=" * 50)

    try:
        for event in app.stream(initial_state):
            for node_name, state_update in event.items():
                print(f"\n[NODE]: {node_name.upper()}")

                if node_name == "gather":
                    payload = state_update.get("api_payload", {})
                    if isinstance(payload, dict) and payload.get("error"):
                        print(f"Evidence gathering failed: {payload.get('error')}")
                    else:
                        print("Evidence gathered.")
                        print(json.dumps(payload, indent=2))

                elif node_name in {"proponent", "skeptic"}:
                    history = state_update.get("debate_history", [])
                    if history:
                        claim = history[-1].get("claim", {})
                        criterion = claim.get("criterion", "Unknown")
                        argument = claim.get("argument", "")
                        keys = claim.get("grounding_keys", [])
                        short_arg = argument[:80] + "..." if len(argument) > 80 else argument
                        print(f"Criterion: {criterion}")
                        print(f"Argument: {short_arg}")
                        print(f"Grounding keys: {keys}")

                elif node_name == "judge":
                    verdict = state_update.get("final_verdict", {})
                    print("Verdict:")
                    print(f"  Net points: {verdict.get('net_points')}")
                    print(f"  Pathogenicity probability: {verdict.get('probability')}")
                    if verdict.get("status") != "complete":
                        print(f"  Status: {verdict.get('status')}")
                        print(f"  Error: {verdict.get('error')}")
                    runtime_errors = verdict.get("runtime_errors", [])
                    if runtime_errors:
                        print("  Runtime errors:")
                        for err in runtime_errors:
                            print(f"    - {err}")
    except Exception as exc:
        print(f"FATAL: Debate execution failed: {exc}")


if __name__ == "__main__":
    main()
