import os
from typing import TypedDict, Literal
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient
from langgraph.graph import StateGraph, START, END

load_dotenv()

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class ResearchState(TypedDict):
    topic: str
    plan: str
    research_findings: str
    analysis: str
    report: str
    review_feedback: str
    revision_count: int
    approved: bool
    status: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.7,
    )


def get_tavily() -> TavilyClient:
    return TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def planner_node(state: ResearchState) -> ResearchState:
    llm = get_llm()
    topic = state["topic"]

    prompt = f"""You are a research planning expert. Create a detailed, structured research plan for the following topic:

Topic: {topic}

Your plan should include:
1. Research objectives (3-5 clear goals)
2. Key questions to answer (5-8 questions)
3. Main subtopics to investigate (4-6 areas)
4. Suggested search queries for web research (5-7 specific queries)
5. Expected structure of the final report

Format the plan in clear markdown with headers and bullet points."""

    response = llm.invoke(prompt)
    return {
        **state,
        "plan": response.content,
        "status": "planner",
    }


def researcher_node(state: ResearchState) -> ResearchState:
    tavily = get_tavily()
    topic = state["topic"]
    plan = state["plan"]

    llm = get_llm()
    query_prompt = f"""Based on this research plan, extract exactly 5 concise web search queries (one per line, no numbering or bullets):

Topic: {topic}

Plan:
{plan}

Output only the 5 search queries, one per line."""

    query_response = llm.invoke(query_prompt)
    queries = [q.strip() for q in query_response.content.strip().split("\n") if q.strip()][:5]

    all_findings = []
    for query in queries:
        try:
            results = tavily.search(query=query, max_results=3)
            for r in results.get("results", []):
                all_findings.append(
                    f"**Source:** {r.get('title', 'Unknown')}\n"
                    f"**URL:** {r.get('url', '')}\n"
                    f"**Content:** {r.get('content', '')[:800]}\n"
                )
        except Exception:
            continue

    findings_text = "\n---\n".join(all_findings) if all_findings else "No findings retrieved."

    return {
        **state,
        "research_findings": findings_text,
        "status": "researcher",
    }


def analyzer_node(state: ResearchState) -> ResearchState:
    llm = get_llm()

    prompt = f"""You are an expert research analyst. Analyze the following research findings and extract key information.

Original Research Plan:
{state["plan"]}

Raw Research Findings:
{state["research_findings"]}

Please provide:
1. **Key Facts & Data Points** – the most important factual information found
2. **Major Themes** – recurring themes and patterns across sources
3. **Key Insights** – non-obvious insights derived from the data
4. **Conflicting Information** – any contradictions or debates found across sources
5. **Source Quality Notes** – brief notes on source reliability
6. **Gaps in Research** – important areas where information was lacking

Format your analysis with clear markdown headers and bullet points."""

    response = llm.invoke(prompt)
    return {
        **state,
        "analysis": response.content,
        "status": "analyzer",
    }


def editor_node(state: ResearchState) -> ResearchState:
    llm = get_llm()
    revision_count = state.get("revision_count", 0)
    feedback = state.get("review_feedback", "")

    revision_instruction = ""
    if feedback:
        revision_instruction = f"""

IMPORTANT - This is revision #{revision_count + 1}. The reviewer provided the following feedback that you MUST incorporate:

{feedback}

Address each point of feedback carefully while maintaining the overall quality of the report."""

    prompt = f"""You are an expert technical writer and researcher. Write a comprehensive, well-structured research report based on the analysis below.{revision_instruction}

Topic: {state["topic"]}

Research Plan:
{state["plan"]}

Analyzed Findings:
{state["analysis"]}

Write a detailed markdown report with the following sections:

# {state["topic"]} – Research Report

## Executive Summary
(2-3 paragraph overview of the entire report and key conclusions)

## Background & Context
(History, definitions, and why this topic matters)

## Key Findings
(The most important discoveries from the research, with supporting evidence)

## Analysis & Insights
(Deep analysis of the findings, patterns, and implications)

## Challenges & Considerations
(Issues, limitations, controversies, or open questions)

## Conclusion
(Final synthesis and forward-looking perspective)

## References
(List all URLs found in the research findings as numbered citations)

Make the report thorough, professional, and well-cited. Use markdown formatting with proper headers, bullet points, and bold text for emphasis."""

    response = llm.invoke(prompt)
    return {
        **state,
        "report": response.content,
        "revision_count": revision_count + 1,
        "status": "editor",
    }


def reviewer_node(state: ResearchState) -> ResearchState:
    llm = get_llm()
    revision_count = state.get("revision_count", 0)

    if revision_count >= 3:
        return {
            **state,
            "approved": True,
            "review_feedback": "",
            "status": "reviewer",
        }

    prompt = f"""You are a senior research editor and quality reviewer. Review the following research report critically.

Topic: {state["topic"]}

Report to Review:
{state["report"]}

Evaluate the report on:
1. **Accuracy** – Are facts correct and well-supported?
2. **Completeness** – Does it cover all important aspects of the topic?
3. **Structure** – Is it logically organized with clear sections?
4. **Clarity** – Is it well-written and easy to understand?
5. **Evidence** – Are claims backed by sources?
6. **Depth** – Is the analysis sufficiently deep and insightful?

Respond in this EXACT format:

DECISION: [APPROVE or REVISE]

FEEDBACK:
[If REVISE: Provide specific, actionable feedback on what must be improved. Be precise about which sections need work and what changes are needed.
If APPROVE: Write "The report meets all quality standards."]"""

    response = llm.invoke(prompt)
    content = response.content.strip()

    approved = "DECISION: APPROVE" in content.upper()

    feedback = ""
    if not approved:
        parts = content.split("FEEDBACK:", 1)
        if len(parts) > 1:
            feedback = parts[1].strip()
        else:
            feedback = content

    return {
        **state,
        "approved": approved,
        "review_feedback": feedback,
        "status": "reviewer",
    }


# ---------------------------------------------------------------------------
# Conditional edge
# ---------------------------------------------------------------------------

def should_revise(state: ResearchState) -> Literal["editor", "__end__"]:
    if state.get("approved", False) or state.get("revision_count", 0) >= 3:
        return "__end__"
    return "editor"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    graph = StateGraph(ResearchState)

    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("analyzer", analyzer_node)
    graph.add_node("editor", editor_node)
    graph.add_node("reviewer", reviewer_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "analyzer")
    graph.add_edge("analyzer", "editor")
    graph.add_edge("editor", "reviewer")
    graph.add_conditional_edges("reviewer", should_revise, {"editor": "editor", "__end__": END})

    return graph.compile()


research_graph = build_graph()
