from typing import TypedDict, List, Dict, Any

class ACMGClaim(TypedDict):
    criterion: str
    argument: str
    grounding_keys: List[str]

class DebateState(TypedDict):
    variant_id: str
    api_payload: dict
    debate_history: List[dict]
    turn_count: int
    retry_count: Dict[str, int]
    runtime_errors: List[str]
    final_verdict: dict
