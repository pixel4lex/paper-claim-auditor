"""Поиск BM25 по всем блокам статьи без разметки человека."""

import json
import math
import re
from collections import Counter


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def retrieve(blocks, query, top_k):
    if not blocks:
        return []
    words = set(tokens(query))
    counts = [Counter(tokens(block["text"])) for block in blocks]
    lengths = [sum(count.values()) for count in counts]
    average = sum(lengths) / len(blocks) or 1
    frequency = Counter()
    for count in counts:
        frequency.update(count.keys())
    ranked = []
    k1, b = 1.5, 0.75
    for index, (block, count) in enumerate(zip(blocks, counts)):
        score = 0.0
        for word in words:
            tf = count[word]
            if not tf:
                continue
            df = frequency[word]
            idf = math.log(1 + (len(blocks) - df + 0.5) / (df + 0.5))
            denominator = tf + k1 * (1 - b + b * lengths[index] / average)
            score += idf * tf * (k1 + 1) / denominator
        ranked.append((score, index, block))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [{"bid": block["bid"], "score": score} for score, _, block in ranked[:top_k]]


def select_context(blocks, ranking, max_chars):
    by_id = {block["bid"]: block for block in blocks}
    selected = []
    used = 0
    for item in ranking:
        block = by_id[item["bid"]]
        size = len(json.dumps(block, ensure_ascii=False))
        if used + size <= max_chars:
            selected.append(block)
            used += size
    if not selected:
        raise ValueError("Ни один полный блок не помещается в бюджет контекста")
    return selected


def _table_key(block):
    if block.get("kind") != "table":
        return None
    label = block.get("label") or (re.match(r"(Table \d+)\.", block["text"]) or [None, None])[1]
    return (block.get("page"), label) if label else None


def retrieve_comparative(blocks, query, top_k):
    """Agent-only deterministic expansion; no labels or source-location hints.

    Rank the whole article, then reserve room for rows of a relevant table.
    Explicitly named subjects are prioritized, followed by peer rows of the
    same table. Ranking remains bounded and does not manufacture evidence.
    """
    base = retrieve(blocks, query, len(blocks))
    if not base or top_k <= 1:
        return base[:top_k]
    by_id = {b["bid"]: b for b in blocks}
    ranks = {x["bid"]: i for i, x in enumerate(base)}
    q = " ".join(query.casefold().split())
    # Select table family from highest ranked table row among top lexical hits.
    candidates = [x for x in base[: max(top_k, 5)] if _table_key(by_id[x["bid"]])]
    if not candidates:
        return base[:top_k]

    def subject(b):
        body = re.sub(r"^Table \d+\.\s*", "", " ".join(b["text"].split()), flags=re.I)
        return body.split(";", 1)[0].strip().casefold()

    def explicit(b):
        s = subject(b)
        return bool(s and len(s) >= 3 and re.search(r"(?<!\w)" + re.escape(s) + r"(?![\w-])", q))

    table = max(candidates, key=lambda x: (explicit(by_id[x["bid"]]), x["score"]))
    key = _table_key(by_id[table["bid"]])
    peers = [x for x in base if _table_key(by_id[x["bid"]]) == key]
    # Explicit model rows get first priority; for extrema include all peers if budget permits.
    peers.sort(key=lambda x: (not explicit(by_id[x["bid"]]), ranks[x["bid"]]))
    extrema = bool(re.search(r"\b(maximum|minimum|highest|lowest|best|worst|top)\b", q))
    quota = min(len(peers), top_k - 1 if extrema else max(2, top_k // 2))
    selected = []
    seen = set()
    for x in [base[0], *peers[:quota], *base]:
        if x["bid"] not in seen:
            selected.append(x)
            seen.add(x["bid"])
        if len(selected) >= top_k:
            break
    return selected


def context_coverage(blocks, selected):
    """Report which relevant table families are only partially represented."""
    totals = Counter(k for b in blocks if (k := _table_key(b)))
    shown = Counter(k for b in selected if (k := _table_key(b)))
    return [
        {
            "page": k[0],
            "table": k[1],
            "shown_rows": n,
            "available_rows": totals[k],
            "complete": n == totals[k],
        }
        for k, n in shown.items()
    ]
