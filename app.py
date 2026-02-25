import json
import os

import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from core.graph import app as debate_graph
from core.security import normalize_variant_id, sanitize_filename_component
from core.state import DebateState

# Use override=True so `.env` edits are picked up without stale process env values.
load_dotenv(override=True)


def _validate_api_key() -> str:
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key:
        return "GROQ_API_KEY is missing from the environment."
    if not api_key.startswith("gsk_"):
        return "GROQ_API_KEY appears invalid (expected prefix 'gsk_')."
    return ""


def _validate_groq_connection() -> str:
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    try:
        llm = ChatGroq(model=model, temperature=0.0)
        llm.invoke("Reply with OK only.")
        return ""
    except Exception as exc:
        lowered = str(exc).lower()
        if "invalid_api_key" in lowered or "invalid api key" in lowered:
            return "GROQ auth failed: API key is invalid or expired."
        if "model" in lowered and ("not found" in lowered or "does not exist" in lowered):
            return f"GROQ model '{model}' is unavailable for this key."
        return "GROQ connectivity check failed. Verify key, model, and network."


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


def _plot_radar_chart(probability: float) -> go.Figure:
    base = max(0.0, min(probability, 1.0)) * 100
    values = [
        base,
        100 - (base * 0.7),
        base * 0.9,
        min(base * 1.1, 95),
        85 + (base - 50) * 0.3,
    ]
    categories = [
        "Pathogenicity",
        "Rarity",
        "Structural Damage",
        "Clinical Consensus",
        "Confidence",
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=values,
            theta=categories,
            fill="toself",
            line_color="#00ff9d",
            fillcolor="rgba(0, 255, 157, 0.25)",
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        height=380,
        paper_bgcolor="#0a0a0a",
        plot_bgcolor="#0a0a0a",
        font=dict(color="#e0e0e0"),
    )
    return fig


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


st.set_page_config(layout="wide", page_title="SNPDebate Terminal", page_icon=":dna:")

st.markdown(
    """
    <style>
        .main {background-color: #0a0a0a; color: #e0e0e0;}
        .stApp {background-color: #0a0a0a;}
        h1, h2, h3 {color: #00ff9d !important;}
        .stButton>button {background-color: #00ff9d; color: #0a0a0a; font-weight: 700; border-radius: 8px;}
        .stButton>button:hover {background-color: #00cc7a;}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("SNPDebate Terminal")
    st.markdown("**Adversarial AI Swarm for Variant Interpretation**")

    variant_id_input = st.text_input(
        "Variant ID (rsID or HGVS)",
        value="rs80357065",
        placeholder="rs80357065",
        max_chars=100,
    )
    initiate_btn = st.button("Initiate AI Swarm", type="primary", use_container_width=True)
    st.caption("Try example variant: rs80357065")

    st.markdown("---")
    st.caption("Built with LangGraph, Groq, and MyVariant")

st.markdown("# SNPDebate")
st.markdown("**Two AI scientists debate variant pathogenicity grounded in API evidence.**")

if initiate_btn:
    key_error = _validate_api_key()
    if key_error:
        st.error(key_error)
        st.stop()

    groq_error = _validate_groq_connection()
    if groq_error:
        st.error(groq_error)
        st.stop()

    try:
        normalized_variant_id = normalize_variant_id(variant_id_input)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    initial_state = _build_initial_state(normalized_variant_id)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("The Courtroom")
        courtroom_container = st.container()

    with col2:
        st.subheader("Raw Evidence")
        evidence_expander = st.expander("API Payload (Proof of Grounding)", expanded=True)
        evidence_placeholder = evidence_expander.empty()

        verdict_container = st.empty()
        radar_container = st.empty()
        export_container = st.empty()

    final_state_export = None
    gather_failed = False

    with st.spinner("AI Swarm is analyzing the variant..."):
        for event in debate_graph.stream(initial_state):
            for node_name, state_update in event.items():
                final_state_export = state_update

                if node_name == "gather":
                    payload = state_update.get("api_payload", {})
                    evidence_placeholder.json(payload)
                    if isinstance(payload, dict) and payload.get("error"):
                        gather_failed = True
                        st.error(f"Error gathering evidence for '{normalized_variant_id}': {payload['error']}")
                    else:
                        st.toast("Raw evidence gathered from MyVariant")

                elif node_name == "proponent":
                    history = state_update.get("debate_history", [])
                    if history:
                        claim = history[-1].get("claim", {})
                        with courtroom_container:
                            with st.chat_message("user", avatar="🔴"):
                                st.markdown(
                                    f"**Proponent (Pathogenic Argument - {claim.get('criterion', 'Unknown')})**"
                                )
                                st.text(claim.get("argument", ""))
                                st.caption(f"Grounded Keys: {claim.get('grounding_keys', [])}")

                elif node_name == "skeptic":
                    history = state_update.get("debate_history", [])
                    if history:
                        claim = history[-1].get("claim", {})
                        with courtroom_container:
                            with st.chat_message("assistant", avatar="🛡️"):
                                st.markdown(
                                    f"**Skeptic (Benign Counter-Argument - {claim.get('criterion', 'Unknown')})**"
                                )
                                st.text(claim.get("argument", ""))
                                st.caption(f"Grounded Keys: {claim.get('grounding_keys', [])}")

                elif node_name == "judge":
                    verdict = state_update.get("final_verdict", {})
                    prob = _safe_float(verdict.get("probability", 0.0))
                    points = _safe_float(verdict.get("net_points", 0.0))
                    runtime_errors = verdict.get("runtime_errors", [])

                    with verdict_container.container():
                        st.subheader("Final Verdict")
                        if gather_failed:
                            st.warning("No verdict generated because evidence could not be gathered.")
                        else:
                            col_metric1, col_metric2 = st.columns(2)
                            with col_metric1:
                                st.metric(
                                    label="Net Points",
                                    value=points,
                                    delta="Pathogenic" if points > 0 else "Benign/Leaning Benign",
                                )
                            with col_metric2:
                                st.metric(label="Pathogenicity Probability", value=f"{prob:.1%}")

                        if verdict.get("status") != "complete":
                            st.warning(verdict.get("error") or "Debate ended with incomplete evidence.")
                        for err in runtime_errors:
                            st.error(err)

                    if not gather_failed:
                        with radar_container.container():
                            st.subheader("Evidence Radar")
                            fig = _plot_radar_chart(prob)
                            st.plotly_chart(fig, use_container_width=True)

        if final_state_export:
            with export_container.container():
                st.markdown("---")
                json_data = json.dumps(final_state_export, indent=2)
                safe_variant = sanitize_filename_component(normalized_variant_id, fallback="variant")
                st.download_button(
                    label="Export Full Debate Trace (JSON)",
                    data=json_data,
                    file_name=f"SNPDebate_Trace_{safe_variant}.json",
                    mime="application/json",
                    use_container_width=True,
                )

            verdict = final_state_export.get("final_verdict", {})
            if isinstance(verdict, dict) and verdict.get("status") == "complete":
                st.success("Debate complete.")
            else:
                if gather_failed:
                    st.info("Debate did not proceed because evidence could not be gathered. Try a different valid rsID/HGVS.")
                else:
                    st.info("Debate finished with partial evidence.")
else:
    st.info("Enter a variant ID in the sidebar and click Initiate AI Swarm.")
