"""Wires the nodes into a LangGraph StateGraph. Read this file first: it IS the architecture.

    START -> intake -> assess_request --(clear?)--> plan_search -> approve_plan -> fetch_postings
                            ^   no |                                                 |  ^
                            |      v                                    enough? yes |  | no, retries left
                            +--- clarify  (PAUSE: interrupt)                         v  |
                                                                  prepare_analysis  broaden_search
                                                                        |
                                                  Send x N batches -> analyze_batch (parallel)
                                                                        |
                                                              compute_stats -> write_brief -> END
"""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from scout import nodes
from scout.state import ScoutState


def build_graph(checkpointer=None):
    graph = StateGraph(ScoutState)

    graph.add_node("intake", nodes.intake)
    graph.add_node("assess_request", nodes.assess_request)
    graph.add_node("clarify", nodes.clarify)
    graph.add_node("plan_search", nodes.plan_search)
    graph.add_node("approve_plan", nodes.approve_plan)
    graph.add_node("fetch_postings", nodes.fetch_postings)
    graph.add_node("broaden_search", nodes.broaden_search)
    graph.add_node("prepare_analysis", nodes.prepare_analysis)
    graph.add_node("analyze_batch", nodes.analyze_batch)
    graph.add_node("compute_stats", nodes.compute_stats_node)
    graph.add_node("write_brief", nodes.write_brief)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "assess_request")

    # Routing decision 1: is the request clear? yes -> plan, no -> pause and ask.
    graph.add_conditional_edges("assess_request", nodes.route_after_assess,
                                {"plan_search": "plan_search", "clarify": "clarify"})
    graph.add_edge("clarify", "assess_request")        # after the user answers, re-assess with the answers in state

    graph.add_edge("plan_search", "approve_plan")      # approve_plan is a no-op unless the optional pause is switched on
    graph.add_edge("approve_plan", "fetch_postings")

    # Routing decision 2: enough relevant postings? yes (or retries used up) -> analyse, no -> broaden and fetch again.
    graph.add_conditional_edges("fetch_postings", nodes.route_after_fetch,
                                {"prepare_analysis": "prepare_analysis", "broaden_search": "broaden_search"})
    graph.add_edge("broaden_search", "fetch_postings")

    # Fan-out: one parallel worker per batch of postings, then merge in compute_stats.
    graph.add_conditional_edges("prepare_analysis", nodes.fan_out, ["analyze_batch", "compute_stats"])
    graph.add_edge("analyze_batch", "compute_stats")

    graph.add_edge("compute_stats", "write_brief")
    graph.add_edge("write_brief", END)

    # The checkpointer is what lets a paused run be resumed later on the same thread_id.
    return graph.compile(checkpointer=checkpointer or MemorySaver())
