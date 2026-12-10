"""Fixed BM25 context and one model decision, without agent steps."""

from .agent import checked_call
from .prompts import RULES
from .retrieval import retrieve, select_context


def run_baseline(row, paper, llm, top_k, max_chars, trace):
    ranking = retrieve(paper["blocks"], row["claim"], top_k)
    blocks = select_context(paper["blocks"], ranking, max_chars)
    trace["retrieval"] = {
        "ranking": ranking,
        "shown_ids": [b["bid"] for b in blocks],
        "total_blocks": len(paper["blocks"]),
    }
    return checked_call(
        llm,
        RULES,
        {"instance_id": row["instance_id"], "claim": row["claim"], "blocks": blocks},
        row["instance_id"],
        blocks,
    )
