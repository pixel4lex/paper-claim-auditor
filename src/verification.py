"""Deterministic arithmetic assistance on retrieved normalized rows only.

No gold labels, no external sources, no rules specific to a claim ID.
Candidate differences are not evidence of entailment by themselves.
"""

import re
from decimal import Decimal
from itertools import combinations

NUMBER = re.compile(r"^[+\-−]?\s*\d+(?:\.\d+)?%?$")
ROW = re.compile(r"^(Table \d+)\. (.+)$", re.S)


def table_cells(block):
    if block.get("kind") != "table":
        return None
    match = ROW.match(" ".join(block["text"].split()))
    if not match:
        return None
    parts = match[2].split("; ")
    conditions = []
    cells = {}
    for part in parts:
        if " = " not in part:
            conditions.append(part)
            continue
        column, value = part.split(" = ", 1)
        if NUMBER.fullmatch(value.strip()):
            cells[column] = Decimal(value.strip().replace("−", "-").replace(" ", "").rstrip("%"))
    if not cells or not conditions:
        return None
    return match[1], conditions, cells


def arithmetic_candidates(blocks, claim, limit=20):
    """Same table, same model, same test/metric column; show both directions by signed delta.
    Never compare easy vs hard columns for a training-condition comparison.
    Only present candidates linked to actual shown bids.
    """
    parsed = []
    for b in blocks:
        row = table_cells(b)
        if row:
            parsed.append((b["bid"], *row))
    claim_tokens = set(re.findall(r"[\w.]+", claim.casefold()))
    candidates = []
    for (a, ta, ca, va), (b, tb, cb, vb) in combinations(parsed, 2):
        # Explicit model must match when present (P24); P08 rows identify different models.
        if ta != tb:
            continue
        if ca[0].startswith("Qwen2.5-") and cb[0].startswith("Qwen2.5-") and ca[0] != cb[0]:
            continue
        for col in va.keys() & vb.keys():
            words = set(re.findall(r"[\w.]+", col.casefold()))
            relevance = len(words & claim_tokens)
            if "all" in words and ("full" in claim_tokens or "overall" in claim_tokens):
                relevance += 2
            if "hard" in words and "hard" in claim_tokens:
                relevance += 1
            if not relevance:
                continue
            if ca[0].casefold() in claim.casefold() and cb[0].casefold() in claim.casefold():
                relevance += 3
            candidates.append(
                (
                    relevance,
                    {
                        "table": ta,
                        "column": col,
                        "left": {
                            "bid": a,
                            "condition": "; ".join(ca),
                            "value": str(va[col]),
                        },
                        "right": {
                            "bid": b,
                            "condition": "; ".join(cb),
                            "value": str(vb[col]),
                        },
                        "right_minus_left": str(vb[col] - va[col]),
                    },
                )
            )
    candidates.sort(
        key=lambda x: (
            -x[0],
            x[1]["table"],
            x[1]["column"],
            x[1]["left"]["bid"],
            x[1]["right"]["bid"],
        )
    )
    return [c for _, c in candidates[:limit]]


VERIFICATION_RULES = """
До выбора вердикта выдели субъект (модель), обучающий режим, тестовую среду/сплит,
метрику, единицу, сравниваемую строку и направление. Не смешивай режим обучения
и столбец теста. Для разницы сравни одинаковую метрику/сплит в разных строках,
если claim сравнивает обучение; абсолютное значение не равно приросту.
При max/min проверь всех сравниваемых кандидатов, при average — все компоненты.
arithmetic_candidates — вычисленные из показанных строк разности (right-left),
а не готовая разметка; используй только те, чьи условия точно соответствуют claim.
Укажи bid, исходные значения, операцию и направление в rationale_short.
Не выдавай совпадение пересказа результата за независимое табличное подтверждение.
Проверь округление, но не округляй несопоставимые метрики до одинакового числа.
"""

SELF_CHECK_RULES = """
Сначала независимо повтори проверку по источнику, затем сопоставь с draft.
Проверь каждый использованный bid, полноту сравнения, направление и арифметику.
Если draft смешал столбцы, субъект или split, это содержательная ошибка.
Если relevant evidence отсутствует, недостаточность не означает противоречие.
При изменении вердикта/ID объясни, какой конкретный факт или недостающий
контекст изменил решение. При сохранении вердикта исправь ошибочное объяснение.
"""


def changes(draft, final):
    return {
        "verdict_changed": draft["verdict"] != final["verdict"],
        "evidence_added": sorted(set(final["predicted_eids"]) - set(draft["predicted_eids"])),
        "evidence_removed": sorted(set(draft["predicted_eids"]) - set(final["predicted_eids"])),
        "rationale_changed": draft["rationale_short"] != final["rationale_short"],
        "model_final_explanation": final["rationale_short"],
    }
