import math
import jmespath
from core.state import DebateState, ACMGClaim
from core.security import is_safe_jmespath

def verify_claim(claim: ACMGClaim, api_payload: dict) -> bool:
    """Verifies that the grounding keys in the claim exist in the API payload."""
    if not isinstance(claim, dict):
        return False
    if not isinstance(api_payload, dict):
        return False

    criterion = claim.get("criterion")
    argument = claim.get("argument")
    grounding_keys = claim.get("grounding_keys")

    if not isinstance(criterion, str) or not criterion.strip():
        return False
    if not isinstance(argument, str) or not argument.strip():
        return False
    if not isinstance(grounding_keys, list) or not grounding_keys:
        return False

    for key in grounding_keys:
        if not is_safe_jmespath(key):
            return False
        try:
            result = jmespath.search(key, api_payload)
        except Exception:
            return False
        if result is None:
            return False
    return True

def calculate_bayesian_score(net_points: float) -> float:
    """Calculates the Bayesian posterior probability of pathogenicity using the Tavtigian framework."""
    # Clamp extreme values for numerical stability and predictable behavior.
    bounded_points = max(min(net_points, 20), -20)
    prior_probability = 0.10
    op = math.pow(2.0801, bounded_points)
    posterior = (op * prior_probability) / ((op * prior_probability) - prior_probability + 1)
    return round(posterior, 4)

def validator_judge(state: DebateState) -> DebateState:
    """LangGraph node to verify debate claims and calculate the final verdict."""
    net_points = 0.0
    valid_claims = 0
    invalid_claims = 0
    
    for turn in state.get("debate_history", []):
        agent_type = turn.get("agent")
        claim = turn.get("claim", {})
        
        # In a real implementation we'd check against actual ACMGClaim types,
        # but here we just safely grab the dict keys.
        is_valid = verify_claim(claim, state.get("api_payload", {}))
        
        if is_valid:
            valid_claims += 1
            if agent_type == "Proponent":
                net_points += 1.0
            elif agent_type == "Skeptic":
                net_points -= 1.0
        else:
            invalid_claims += 1
                
    posterior = calculate_bayesian_score(net_points)

    payload_error = ""
    api_payload = state.get("api_payload", {})
    if isinstance(api_payload, dict):
        payload_error = str(api_payload.get("error", "")).strip()
    runtime_errors = state.get("runtime_errors", [])
    if not isinstance(runtime_errors, list):
        runtime_errors = []
    
    state["final_verdict"] = {
        "net_points": net_points,
        "probability": posterior,
        "turn_evaluated": state.get("turn_count", 0),
        "valid_claims": valid_claims,
        "invalid_claims": invalid_claims,
        "status": "incomplete" if payload_error or runtime_errors else "complete",
        "error": payload_error,
        "runtime_errors": runtime_errors,
    }
    
    return state
