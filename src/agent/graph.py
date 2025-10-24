from langgraph.graph import StateGraph, END
from src.schemas.models import GraphState
from src.agent.nodes import AgentNodes

def create_workflow(agent_nodes: AgentNodes):
    """Creates and compiles the LangGraph workflow."""
    workflow = StateGraph(GraphState)

    # Add nodes to the graph
    workflow.add_node("deconstruct_jd", agent_nodes.deconstruct_jd)
    workflow.add_node("retrieve_kb_context", agent_nodes.retrieve_kb_context)
    workflow.add_node("retrieve_candidate_chunks", agent_nodes.retrieve_candidate_chunks)
    workflow.add_node("analyze_candidates", agent_nodes.analyze_candidates)
    workflow.add_node("rank_and_finalize", agent_nodes.rank_and_finalize)

    # Define the graph's execution flow
    workflow.set_entry_point("deconstruct_jd")
    workflow.add_edge("deconstruct_jd", "retrieve_kb_context")
    workflow.add_edge("retrieve_kb_context", "retrieve_candidate_chunks")
    workflow.add_edge("retrieve_candidate_chunks", "analyze_candidates")
    workflow.add_edge("analyze_candidates", "rank_and_finalize")
    workflow.add_edge("rank_and_finalize", END)

    return workflow.compile()