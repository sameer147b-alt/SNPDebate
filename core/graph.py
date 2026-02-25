from langgraph.graph import StateGraph, START, END
from core.state import DebateState
from agents.evidence_gatherer import gather_evidence
from agents.proponent import proponent_agent
from agents.skeptic import skeptic_agent
from core.judge import validator_judge

MAX_DEBATE_TURNS = 2


def route_after_gather(state: DebateState) -> str:
    """Skip model calls when evidence gathering fails."""
    payload = state.get("api_payload", {})
    if isinstance(payload, dict) and payload.get("error"):
        return "judge"
    return "proponent"


def route_debate(state: DebateState) -> str:
    """Conditional routing: Loops the debate back to the proponent until turn count is met."""
    payload = state.get("api_payload", {})
    if isinstance(payload, dict) and payload.get("error"):
        return END
    if state.get("turn_count", 0) < MAX_DEBATE_TURNS:
        return "proponent"
    return END

workflow = StateGraph(DebateState)

workflow.add_node("gather", gather_evidence)
workflow.add_node("proponent", proponent_agent)
workflow.add_node("skeptic", skeptic_agent)
workflow.add_node("judge", validator_judge)

workflow.add_edge(START, "gather")
workflow.add_conditional_edges("gather", route_after_gather)
workflow.add_edge("proponent", "skeptic")
workflow.add_edge("skeptic", "judge")

workflow.add_conditional_edges("judge", route_debate)

app = workflow.compile()
