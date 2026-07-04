"""Assemble the agent nodes into a LangGraph ``StateGraph``."""

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from tradingagents.agents import (
    create_bear_researcher,
    create_bull_researcher,
    create_fundamentals_analyst,
    create_market_analyst,
    create_msg_delete,
    create_neutral_debator,
    create_news_analyst,
    create_research_manager,
    create_risk_manager,
    create_risky_debator,
    create_safe_debator,
    create_social_media_analyst,
    create_trader,
)
from tradingagents.agents.utils.agent_states import AgentState


class GraphSetup:
    def __init__(
        self,
        quick_thinking_llm,
        deep_thinking_llm,
        toolkit,
        conditional_logic,
        memories,
    ):
        self.quick_llm = quick_thinking_llm
        self.deep_llm = deep_thinking_llm
        self.toolkit = toolkit
        self.conditional_logic = conditional_logic
        # memories: dict with keys bull, bear, trader, invest_judge, risk_judge
        self.memories = memories

    # The analyst configuration: name -> (factory, [tools], clear-node label)
    def _analyst_specs(self):
        return {
            "market": (
                create_market_analyst,
                [self.toolkit.get_YFin_data, self.toolkit.get_stockstats_indicators_report],
                self.conditional_logic.should_continue_market,
                "Market Analyst",
            ),
            "social": (
                create_social_media_analyst,
                [self.toolkit.get_social_sentiment],
                self.conditional_logic.should_continue_social,
                "Social Analyst",
            ),
            "news": (
                create_news_analyst,
                [self.toolkit.get_company_news, self.toolkit.get_global_news],
                self.conditional_logic.should_continue_news,
                "News Analyst",
            ),
            "fundamentals": (
                create_fundamentals_analyst,
                [self.toolkit.get_fundamentals],
                self.conditional_logic.should_continue_fundamentals,
                "Fundamentals Analyst",
            ),
        }

    # ------------------------------------------------------------------ #
    def build_analyst_runners(self, selected_analysts):
        """Return (key, node_fn, tools, report_field, label) for parallel mode."""
        specs = self._analyst_specs()
        field_by_key = {
            "market": "market_report",
            "social": "sentiment_report",
            "news": "news_report",
            "fundamentals": "fundamentals_report",
        }
        runners = []
        for key in selected_analysts:
            factory, tools, _cond, label = specs[key]
            node = factory(self.quick_llm, self.toolkit)
            runners.append((key, node, tools, field_by_key[key], label))
        return runners

    def _add_downstream(self, graph):
        """Add the research → trader → risk nodes and edges (shared)."""
        graph.add_node("Bull Researcher", create_bull_researcher(self.deep_llm, self.memories["bull"]))
        graph.add_node("Bear Researcher", create_bear_researcher(self.deep_llm, self.memories["bear"]))
        graph.add_node("Research Manager", create_research_manager(self.deep_llm, self.memories["invest_judge"]))
        graph.add_node("Trader", create_trader(self.quick_llm, self.memories["trader"]))
        graph.add_node("Risky Analyst", create_risky_debator(self.quick_llm))
        graph.add_node("Safe Analyst", create_safe_debator(self.quick_llm))
        graph.add_node("Neutral Analyst", create_neutral_debator(self.quick_llm))
        graph.add_node("Risk Judge", create_risk_manager(self.deep_llm, self.memories["risk_judge"]))

        graph.add_conditional_edges(
            "Bull Researcher",
            self.conditional_logic.should_continue_debate,
            {"Bear Researcher": "Bear Researcher", "Research Manager": "Research Manager"},
        )
        graph.add_conditional_edges(
            "Bear Researcher",
            self.conditional_logic.should_continue_debate,
            {"Bull Researcher": "Bull Researcher", "Research Manager": "Research Manager"},
        )
        graph.add_edge("Research Manager", "Trader")
        graph.add_edge("Trader", "Risky Analyst")
        graph.add_conditional_edges(
            "Risky Analyst",
            self.conditional_logic.should_continue_risk_analysis,
            {"Safe Analyst": "Safe Analyst", "Risk Judge": "Risk Judge"},
        )
        graph.add_conditional_edges(
            "Safe Analyst",
            self.conditional_logic.should_continue_risk_analysis,
            {"Neutral Analyst": "Neutral Analyst", "Risk Judge": "Risk Judge"},
        )
        graph.add_conditional_edges(
            "Neutral Analyst",
            self.conditional_logic.should_continue_risk_analysis,
            {"Risky Analyst": "Risky Analyst", "Risk Judge": "Risk Judge"},
        )
        graph.add_edge("Risk Judge", END)

    def setup_downstream_graph(self):
        """Graph for parallel mode: analysts already ran, start at Bull."""
        graph = StateGraph(AgentState)
        self._add_downstream(graph)
        graph.add_edge(START, "Bull Researcher")
        return graph.compile()

    def setup_graph(self, selected_analysts=("market", "social", "news", "fundamentals")):
        if not selected_analysts:
            raise ValueError("At least one analyst must be selected.")

        graph = StateGraph(AgentState)
        specs = self._analyst_specs()

        analyst_node_names = {}
        clear_node_names = {}

        # --- Analyst nodes + their tool loops ---------------------------- #
        for key in selected_analysts:
            factory, tools, cond, label = specs[key]
            node = factory(self.quick_llm, self.toolkit)
            tools_node = ToolNode(tools)
            clear_node = create_msg_delete()

            analyst_node_names[key] = label
            clear_label = f"Msg Clear {label.split()[0]}"
            clear_node_names[key] = clear_label

            graph.add_node(label, node)
            graph.add_node(f"tools_{key}", tools_node)
            graph.add_node(clear_label, clear_node)

        # --- Research + trader + risk nodes & edges (shared) ------------- #
        self._add_downstream(graph)

        # --- Wire analysts in series ------------------------------------- #
        keys = list(selected_analysts)
        graph.add_edge(START, analyst_node_names[keys[0]])

        cond_map = {
            "market": (self.conditional_logic.should_continue_market, "tools_market"),
            "social": (self.conditional_logic.should_continue_social, "tools_social"),
            "news": (self.conditional_logic.should_continue_news, "tools_news"),
            "fundamentals": (
                self.conditional_logic.should_continue_fundamentals,
                "tools_fundamentals",
            ),
        }

        for i, key in enumerate(keys):
            label = analyst_node_names[key]
            clear_label = clear_node_names[key]
            cond_fn, tools_node = cond_map[key]

            graph.add_conditional_edges(
                label,
                cond_fn,
                {tools_node: tools_node, clear_label: clear_label},
            )
            graph.add_edge(tools_node, label)

            if i < len(keys) - 1:
                graph.add_edge(clear_label, analyst_node_names[keys[i + 1]])
            else:
                graph.add_edge(clear_label, "Bull Researcher")

        return graph.compile()
