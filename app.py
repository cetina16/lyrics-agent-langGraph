import os
import argparse
from typing import Dict, List, Any

import pandas as pd
from dotenv import load_dotenv
from sacrebleu.metrics import CHRF
import syllapy
from difflib import get_close_matches

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

# Data & Scoring Utilities

DF: pd.DataFrame | None = None
TURKISH_LINES: List[str] = []
CHRF_METRIC = CHRF(word_order=2)


def init_dataset(csv_path: str, turkish_col: str = "turkish_line", ref_col: str = "ref_en_line") -> None:
    """Load dataset once and cache searchable fields."""
    global DF, TURKISH_LINES
    DF = pd.read_csv(csv_path)
    if turkish_col not in DF.columns or ref_col not in DF.columns:
        raise ValueError(f"CSV must include columns '{turkish_col}' and '{ref_col}'. Found: {list(DF.columns)}")
    # Keep only the necessary columns
    DF = DF[[turkish_col, ref_col]].dropna().rename(columns={turkish_col: "tr", ref_col: "ref_en"})
    TURKISH_LINES = DF["tr"].astype(str).tolist()


def turkish_syllable_count(text: str) -> int:
    """Very simple Turkish syllable approximation: count vowel groups.
    Works well for most lyrics; treat at least 1.
    """
    vowels = set("aeıioöuüAEIİOÖUÜ")
    count, prev_vowel = 0, False
    for ch in text:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    return max(1, count)


def english_syllable_count(text: str) -> int:
    """Use syllapy for a quick English syllable estimate (word-level)."""
    return max(1, sum(syllapy.count(w) for w in str(text).split()))

# Tools (exposed to the agent)

@tool
def get_reference(turkish_line: str, k: int = 1) -> Dict[str, Any]:
    """Look up the closest Turkish line(s) from the dataset and return their reference translation(s).

    Args:
        turkish_line: The Turkish lyric line to search for.
        k: Number of nearest neighbors to return (default 1).

    Returns:
        {"matches": [{"turkish": ..., "reference": ..., "similarity_hint": ...}, ...]}
    """
    if DF is None:
        raise RuntimeError("Dataset not initialized. Call init_dataset() at startup.")
    query = (turkish_line or "").strip()
    if not query:
        return {"matches": []}

    # Very light-weight fuzzy matching via difflib (good enough for a tiny demo)
    candidates = get_close_matches(query, TURKISH_LINES, n=max(1, k), cutoff=0.0)
    rows = []
    for c in candidates:
        row = DF[DF["tr"] == c].iloc[0]
        # similarity hint: ratio on length-normalized shared prefix
        sim_hint = round(min(len(os.path.commonprefix([query, c])) / max(len(query), 1), 1.0), 3)
        rows.append({"turkish": row["tr"], "reference": row["ref_en"], "similarity_hint": sim_hint})
    return {"matches": rows}


@tool
def score_translation(candidate_en: str, reference_en: str, original_tr: str) -> Dict[str, Any]:
    """Score a candidate English translation against a reference and Turkish source.

    Metrics:
      - chrF++ (0–100, higher is better)
      - English syllable count
      - Turkish syllable count
      - Absolute syllable difference (|en - tr|)

    Returns a dict with the metrics and a boolean 'meets_threshold' using defaults
    (chrF >= 60.0 and syllable_diff <= 2).
    """
    cand = (candidate_en or "").strip()
    ref = (reference_en or "").strip()
    tr = (original_tr or "").strip()
    if not cand or not ref or not tr:
        return {
            "chrF": 0.0,
            "syll_en": 0,
            "syll_tr": 0,
            "syll_diff": 999,
            "meets_threshold": False,
            "note": "Missing input(s) for scoring.",
        }
    chrf_score = float(CHRF_METRIC.sentence_score(cand, [ref]).score)
    syll_en = english_syllable_count(cand)
    syll_tr = turkish_syllable_count(tr)
    diff = abs(syll_en - syll_tr)
    meets = (chrf_score >= 60.0) and (diff <= 2)
    return {
        "chrF": round(chrf_score, 2),
        "syll_en": int(syll_en),
        "syll_tr": int(syll_tr),
        "syll_diff": int(diff),
        "meets_threshold": bool(meets),
    }

# LLM setup

def build_llm():
    """Create a Chat LLM (OpenAI or Azure OpenAI) and bind our tools."""
    try:
        from langchain_openai import AzureChatOpenAI, ChatOpenAI
    except Exception as e:
        raise RuntimeError("langchain-openai is required. Did you install requirements?") from e

    if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"):
        model = AzureChatOpenAI(
            azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
            temperature=0.2,
        )
    else:
        model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.2)

    # Bind tool schemas to enable function calling
    return model.bind_tools([get_reference, score_translation])

# Agent graph (minimal agent loop)

SYSTEM_PROMPT = (
    "You are a translation agent for Turkish song lyrics.\n"
    "Tools available: get_reference (to fetch the closest reference from the dataset),\n"
    "score_translation (to evaluate your current draft vs reference and syllable alignment).\n\n"
    "Behavior:\n"
    "1) Always call get_reference first to see the nearest reference translation.\n"
    "2) Propose an English draft. If a reference exists, consider style and fidelity.\n"
    "3) Call score_translation with (candidate_en, reference_en, original_tr).\n"
    "4) If chrF < 60 or |syllables_en - syllables_tr| > 2, revise and re-score (up to 3 attempts).\n"
    "5) When satisfied, STOP calling tools and return a final JSON object ONLY with keys:\n"
    "   {\"final_translation\": str, \"chrF\": float, \"syllable_en\": int, \"syllable_tr\": int, \"syllable_diff\": int, \"used_reference\": bool, \"note\": str}.\n"
    "Keep the translation singable and natural; prioritize meaning, then syllables."
)


def make_agent_node(llm):
    def agent_node(state: MessagesState):
        messages = state.get("messages", [])
        if not messages:
            raise RuntimeError("No user input found in state.messages")
        response = llm.invoke([SystemMessage(content=SYSTEM_PROMPT)] + messages)
        return {"messages": [response]}
    return agent_node


def build_graph(llm):
    tools = {t.name: t for t in [get_reference, score_translation]}
    tool_node = ToolNode(tools)

    graph = StateGraph(MessagesState)
    graph.add_node("agent", make_agent_node(llm))
    graph.add_node("tools", tool_node)

    # agent -> (tools or END), tools -> agent
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", "end": END})
    graph.add_edge("tools", "agent")
    return graph.compile()

# CLI

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Lyrics Agent: TR->EN with dataset-aware scoring")
    parser.add_argument("--csv", required=True, help="Path to dataset CSV with columns turkish_line, ref_en_line")
    parser.add_argument("--query", required=False, default=None, help="A Turkish lyric line to translate")
    args = parser.parse_args()

    init_dataset(args.csv)
    llm = build_llm()
    graph = build_graph(llm)

    def run_once(turkish_line: str) -> str:
        state = {"messages": [HumanMessage(content=f"Original TR line: {turkish_line}")]} 
        result = graph.invoke(state)
        # Find the last AI message content
        msgs: List[Any] = result.get("messages", [])
        last = msgs[-1] if msgs else None
        if isinstance(last, AIMessage):
            return last.content
        return str(last)

    if args.query:
        out = run_once(args.query)
        print("\n=== AGENT OUTPUT ===\n")
        print(out)
    else:
        print("Interactive mode. Type a Turkish lyric line (empty to quit).\n")
        while True:
            try:
                q = input("TR> ").strip()
            except (KeyboardInterrupt, EOFError):
                print() ; break
            if not q:
                break
            print("\nWorking...\n")
            print(run_once(q))
            print()


if __name__ == "__main__":
    main()
