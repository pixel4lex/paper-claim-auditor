"""Separate claim analysis, article retrieval, verification, and self-check."""

from .prompts import RULES
from .retrieval import context_coverage, retrieve_comparative, select_context
from .validation import validate_prediction
from .verification import (
    SELF_CHECK_RULES,
    VERIFICATION_RULES,
    arithmetic_candidates,
    changes,
)


def checked_call(llm, prompt, payload, instance_id, blocks):
    result = llm.ask(prompt, payload)
    return validate_prediction(result, instance_id, [b["bid"] for b in blocks])


def run_agent(row, paper, llm, top_k, max_chars, trace):
    analysis = llm.ask(
        "Разбери claim для поиска по статье. Верни JSON с полями search_query (строка) "
        "и checks (список строк): методы, датасеты, метрики, числа, область вывода. "
        "Не выноси вердикт и не добавляй факты.",
        {"claim": row["claim"]},
    )
    if (
        not isinstance(analysis, dict)
        or not isinstance(analysis.get("search_query"), str)
        or not isinstance(analysis.get("checks"), list)
        or any(not isinstance(x, str) for x in analysis["checks"])
    ):
        raise ValueError("Некорректный разбор утверждения")
    trace["analysis"] = analysis
    query = row["claim"] + " " + analysis["search_query"]
    ranking = retrieve_comparative(paper["blocks"], query, top_k)
    blocks = select_context(paper["blocks"], ranking, max_chars)
    trace["retrieval"] = {
        "ranking": ranking,
        "shown_ids": [b["bid"] for b in blocks],
        "total_blocks": len(paper["blocks"]),
        "table_coverage": context_coverage(paper["blocks"], blocks),
    }
    payload = {
        "instance_id": row["instance_id"],
        "claim": row["claim"],
        "checks": analysis["checks"],
        "blocks": blocks,
        "table_coverage": trace["retrieval"]["table_coverage"],
    }
    payload["arithmetic_candidates"] = arithmetic_candidates(blocks, row["claim"])
    trace["verification_arithmetic"] = payload["arithmetic_candidates"]
    draft = checked_call(llm, RULES + VERIFICATION_RULES, payload, row["instance_id"], blocks)
    trace["draft"] = draft
    # Дополнительный поиск позволяет проверке увидеть блоки, не попавшие в первый запрос.
    expanded = retrieve_comparative(paper["blocks"], query, min(len(paper["blocks"]), top_k * 2))
    # Сначала сохраняем все уже показанные блоки, затем добавляем новые.
    shown_ids = {b["bid"] for b in blocks}
    combined = [{"bid": b["bid"]} for b in blocks] + [
        x for x in expanded if x["bid"] not in shown_ids
    ]
    check_blocks = select_context(paper["blocks"], combined, max_chars)
    trace["self_check_context"] = [b["bid"] for b in check_blocks]
    trace["self_check_table_coverage"] = context_coverage(paper["blocks"], check_blocks)
    check_payload = dict(
        payload,
        blocks=check_blocks,
        draft=draft,
        table_coverage=trace["self_check_table_coverage"],
        arithmetic_candidates=arithmetic_candidates(check_blocks, row["claim"]),
    )
    trace["self_check_arithmetic"] = check_payload["arithmetic_candidates"]
    final = checked_call(
        llm,
        RULES + VERIFICATION_RULES + SELF_CHECK_RULES,
        check_payload,
        row["instance_id"],
        check_blocks,
    )
    trace["self_check"] = final
    trace["changed"] = final != draft
    trace["decision_changes"] = changes(draft, final)
    return final
