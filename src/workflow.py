"""End-to-end Agentic Workflow (LangGraph when installed, pure-Python StateGraph fallback)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict
import uuid

from src.agent_reflection import ReflectionHealthAgent
from src.guardrails import evaluate_guardrails
from src.llm_client import GeminiClientWrapper
from src.rag_retriever import PublicHealthRAGRetriever
from src.schemas import AssistantResult, CritiqueReport, GuardrailResult, RetrievedSource

try:
    from langgraph.graph import END, START, StateGraph  # type: ignore
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False


class GraphState(TypedDict, total=False):
    interaction_id: str
    raw_query: str
    top_k: int
    human_feedback: str
    guardrail: GuardrailResult
    retrieved_sources: list[RetrievedSource]
    low_retrieval_confidence: bool
    draft_answer: str
    critique: CritiqueReport
    improved_answer: str
    trace_steps: list[str]


class HealthcareLiteratureAssistant:
    """Orchestrates Guardrails -> M3 RAG -> Generate -> M4 Critique -> Improve -> M1 HITL."""

    def __init__(
        self,
        corpus_path: str | Path | None = None,
        api_key: str | None = None,
        model: str | None = None,
        use_embeddings: bool = False,
    ) -> None:
        base_dir = Path(__file__).resolve().parent.parent
        resolved_corpus = Path(corpus_path) if corpus_path else base_dir / "data" / "approved_public_health_docs.csv"

        self.llm = GeminiClientWrapper(api_key=api_key, model=model)
        self.retriever = PublicHealthRAGRetriever(
            corpus_path=resolved_corpus,
            genai_client=self.llm.client,
            embedding_model=self.llm.embedding_model,
            use_embeddings=use_embeddings,
        )
        self.agent = ReflectionHealthAgent(self.llm)
        self._langgraph_app = self._build_langgraph() if HAS_LANGGRAPH else None

    def _node_guardrails(self, state: GraphState) -> dict[str, Any]:
        guardrail = evaluate_guardrails(state["raw_query"])
        steps = list(state.get("trace_steps", []))
        steps.append(f"1. Guardrails & Privacy Check -> {guardrail.status} (escalation={guardrail.escalation_required})")
        return {"guardrail": guardrail, "trace_steps": steps}

    def _node_retrieve(self, state: GraphState) -> dict[str, Any]:
        guardrail = state["guardrail"]
        steps = list(state.get("trace_steps", []))
        if guardrail.status == "BLOCK_PHI":
            steps.append("2. M3 RAG Retrieval -> Skipped (personal medical data blocked by privacy guardrail)")
            return {
                "retrieved_sources": [],
                "low_retrieval_confidence": True,
                "trace_steps": steps,
            }
        top_k = int(state.get("top_k", 3))
        sources, low_conf = self.retriever.retrieve(guardrail.sanitized_query, top_k=top_k)
        src_ids = [s.doc_id for s in sources]
        steps.append(f"2. M3 RAG Retrieval -> {src_ids or ['NONE']} (low_confidence={low_conf})")
        return {
            "retrieved_sources": sources,
            "low_retrieval_confidence": low_conf,
            "trace_steps": steps,
        }

    def _node_generate_draft(self, state: GraphState) -> dict[str, Any]:
        draft = self.agent.generate_draft(
            sanitized_query=state["guardrail"].sanitized_query,
            guardrail=state["guardrail"],
            sources=state.get("retrieved_sources", []),
            low_confidence=bool(state.get("low_retrieval_confidence", False)),
        )
        steps = list(state.get("trace_steps", []))
        steps.append("3. Basic Agent -> Generated initial grounded draft")
        return {"draft_answer": draft, "trace_steps": steps}

    def _node_critique(self, state: GraphState) -> dict[str, Any]:
        critique = self.agent.critique_draft(
            sanitized_query=state["guardrail"].sanitized_query,
            guardrail=state["guardrail"],
            sources=state.get("retrieved_sources", []),
            draft_answer=state["draft_answer"],
            low_confidence=bool(state.get("low_retrieval_confidence", False)),
        )
        steps = list(state.get("trace_steps", []))
        steps.append(
            f"4. M4 Reviewer Agent (Reflection) -> verdict={critique.verdict}, score={critique.overall_score}/5, issues={len(critique.issues)}"
        )
        return {"critique": critique, "trace_steps": steps}

    def _node_improve(self, state: GraphState) -> dict[str, Any]:
        improved = self.agent.improve_answer(
            sanitized_query=state["guardrail"].sanitized_query,
            guardrail=state["guardrail"],
            sources=state.get("retrieved_sources", []),
            draft_answer=state["draft_answer"],
            critique=state["critique"],
            low_confidence=bool(state.get("low_retrieval_confidence", False)),
            human_feedback=state.get("human_feedback", ""),
        )
        steps = list(state.get("trace_steps", []))
        steps.append("5. Reflection Refiner -> Produced improved grounded answer + source display")
        return {"improved_answer": improved, "trace_steps": steps}

    def _build_langgraph(self) -> Any:
        graph = StateGraph(GraphState)
        graph.add_node("guardrails", self._node_guardrails)
        graph.add_node("retrieve", self._node_retrieve)
        graph.add_node("generate_draft", self._node_generate_draft)
        graph.add_node("critique", self._node_critique)
        graph.add_node("improve", self._node_improve)

        graph.add_edge(START, "guardrails")
        graph.add_edge("guardrails", "retrieve")
        graph.add_edge("retrieve", "generate_draft")
        graph.add_edge("generate_draft", "critique")
        graph.add_edge("critique", "improve")
        graph.add_edge("improve", END)
        return graph.compile()

    def run(
        self,
        user_query: str,
        top_k: int = 3,
        human_feedback: str = "",
    ) -> AssistantResult:
        """Execute the full M3 RAG + Basic Agent + Reflection pipeline and prepare M1 HITL output."""
        interaction_id = f"INT-{uuid.uuid4().hex[:8].upper()}"
        state: GraphState = {
            "interaction_id": interaction_id,
            "raw_query": user_query,
            "top_k": top_k,
            "human_feedback": human_feedback,
            "trace_steps": [],
        }

        if self._langgraph_app is not None:
            final_state = self._langgraph_app.invoke(state)
            orchestrator = "langgraph"
        else:
            state.update(self._node_guardrails(state))
            state.update(self._node_retrieve(state))
            state.update(self._node_generate_draft(state))
            state.update(self._node_critique(state))
            state.update(self._node_improve(state))
            final_state = state
            orchestrator = "python_state_pipeline"

        guardrail: GuardrailResult = final_state["guardrail"]
        hitl_initial = "ESCALATED" if guardrail.escalation_required else "PENDING"
        trace_steps = list(final_state.get("trace_steps", []))
        trace_steps.append(
            f"6. M1 Human-in-the-Loop Gate -> initial_status={hitl_initial} (awaiting human review/sign-off)"
        )

        mode_label = (
            f"gemini_live:{self.llm.model}+{orchestrator}"
            if self.llm.is_live
            else f"offline_deterministic+{orchestrator}"
        )

        return AssistantResult(
            interaction_id=interaction_id,
            sanitized_query=guardrail.sanitized_query,
            guardrail=guardrail,
            retrieved_sources=final_state.get("retrieved_sources", []),
            low_retrieval_confidence=bool(final_state.get("low_retrieval_confidence", False)),
            draft_answer=final_state["draft_answer"],
            critique=final_state["critique"],
            improved_answer=final_state["improved_answer"],
            final_display_text=final_state["improved_answer"],
            hitl_status=hitl_initial,  # type: ignore[arg-type]
            hitl_note="",
            execution_mode=mode_label,
            trace_steps=trace_steps,
        )
