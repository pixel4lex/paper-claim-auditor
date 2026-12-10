"""Lossless enrichment of the supplied P24 extraction; retains all original bid/text."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "data/papers/P24.json"
AUTHORS = [
    "Zhiheng Xi",
    "Xin Guo",
    "Jiaqi Liu",
    "Jiazheng Zhang",
    "Yutao Fan",
    "Zhihao Zhang",
    "Shichun Liu",
    "Mingxu Chai",
    "Xiaowei Shi",
    "Yitao Zhai",
    "Xunliang Cai",
    "Tao Gui",
    "Qi Zhang",
    "Xuanjing Huang",
]
URL = "https://proceedings.mlr.press/v306/xi26b.html"
ENVS = ["WebShop", "SearchQA", "TextCraft", "AlfWorld", "BabyAI"]


def enrich(paper):
    blocks = [b for b in paper["blocks"] if b.get("representation") != "p24_normalized_row"]
    by = {b["bid"]: b for b in blocks}

    def get(n):
        return by[f"b{n:04d}"]

    def lines(n):
        return get(n)["text"].strip().splitlines()

    def assign(lo, hi, section):
        for n in range(lo, hi + 1):
            get(n)["section"] = section

    # The PDF is two-column and figures/tables float; explicit exceptions below.
    ranges = [
        (1, 3, "Front matter"),
        (4, 5, "Abstract"),
        (6, 24, "1. Introduction"),
        (26, 29, "1. Introduction"),
        (30, 36, "2.1. RL for LLM Agents"),
        (37, 41, "2.2. Generalization and Forgetting by Post-training"),
        (42, 58, "3.1. Preliminaries"),
        (59, 63, "3.2. Experimental Settings"),
        (64, 105, "4. Intra-environment generalization"),
        (106, 127, "5. Inter-environment generalization"),
        (128, 296, "6. Sequential RFT"),
        (297, 299, "7. Further Analysis and Discussion"),
        (300, 342, "6. Sequential RFT"),
        (343, 347, "7. Further Analysis and Discussion"),
        (348, 349, "8. Conclusion"),
        (350, 351, "Acknowledgements"),
        (352, 353, "Impact Statement"),
        (354, 429, "7. Further Analysis and Discussion (floating Figure 6)"),
        (430, 430, "Impact Statement"),
        (431, 525, "References"),
        (526, 527, "Appendix A. Limitations and Future Work"),
        (528, 536, "Appendix B. Dataset Details"),
        (537, 553, "Appendix C. GRPO"),
        (554, 558, "Appendix D. Stability"),
        (559, 566, "Appendix E. Ablation"),
        (567, 581, "Appendix F. More Algorithms"),
        (582, 588, "Appendix G. Post-training Strategies"),
        (589, 590, "Appendix H. Sequential Training"),
        (591, 592, "Appendix I. Turns and Tokens"),
        (593, 641, "Appendix J. Failure Modes"),
        (642, 646, "Appendix K. Case Study"),
        (647, 654, "Appendix H. Sequential Training"),
        (655, 657, "Appendix K. Case Study"),
        (658, 704, "Appendix I. Turns and Tokens (floating Figure 8)"),
        (705, 852, "Appendix J. Failure Modes (floating Figure 9)"),
        (853, 949, "Appendix K. Case Study"),
    ]
    for args in ranges:
        assign(*args)
    assign(8, 9, "Front matter")
    assign(10, 22, "1. Introduction (Figure 1)")
    assign(33, 35, "3.2. Experimental Settings (Table 1)")
    assign(99, 104, "5. Inter-environment generalization")
    for b in blocks:
        if (b["page"] > 1 and b["text"].strip() == paper["title"]) or b["text"].strip() == str(
            b["page"]
        ):
            b["section"] = "Page header/footer"
        if b["text"].startswith("Figure ") and not re.match(r"^Figure \d+\.", b["text"]):
            b["kind"] = "text"
    # Existing table rows keep identifiers and content.
    for n in [
        34,
        35,
        66,
        67,
        68,
        102,
        103,
        104,
        531,
        532,
        535,
        536,
        557,
        558,
        562,
        563,
        564,
        565,
        566,
        573,
        574,
        575,
        576,
        577,
        580,
        581,
        585,
        586,
        587,
        588,
        648,
        649,
        650,
        651,
        652,
        653,
        654,
    ]:
        get(n)["kind"] = "table"
    added = []

    def row(table, source, condition, cols, values):
        assert len(cols) == len(values), (table, source, cols, values)
        b = get(source)
        added.append(
            {
                "bid": f"b{950 + len(added):04d}",
                "kind": "table",
                "section": b["section"],
                "page": b["page"],
                "label": f"Table {table}",
                "bbox": b["bbox"],
                "text": f"Table {table}. {condition}; "
                + "; ".join(f"{c} = {v}" for c, v in zip(cols, values)),
                "representation": "p24_normalized_row",
                "source_bid": b["bid"],
            }
        )

    def chunks(seq, n):
        assert len(seq) % n == 0, (len(seq), n)
        return [seq[i : i + n] for i in range(0, len(seq), n)]

    for v in chunks(get(35)["text"].split(), 7):
        row(1, 35, v[0], ["Type", "DEN", "VAL", "ACT", "KNWL", "STR"], v[1:])
    for env, typ, actions in [
        ("WebShop", "Web Navigation", "search, click"),
        ("SearchQA", "Q&A Search", "search, answer"),
        ("TextCraft", "Text-based Game", "get, craft, inventory"),
        (
            "AlfWorld",
            "Household",
            "go to, open, close, take from, put in/on, use, heat, cool, clean, slice, inventory, look, examine",
        ),
        (
            "BabyAI",
            "Embodied",
            "turn right, turn left, move forward, go to, go through, toggle and go through, toggle, pickup, drop, check available actions",
        ),
    ]:
        assert actions in " ".join(get(532)["text"].split())
        row(4, 532, env, ["Type", "Action spaces"], [typ, actions])
    for v in chunks(lines(536), 7):
        row(
            5,
            536,
            v[0],
            [
                "Train easy",
                "Train hard",
                "Train all",
                "Test easy",
                "Test hard",
                "Test all",
            ],
            v[1:],
        )
    for v in chunks(lines(558), 6):
        row(6, 558, "Qwen2.5-3B-Instruct; " + v[0], ENVS, v[1:])
    for n in [564, 566]:
        for v in chunks(lines(n), 9):
            row(
                7,
                n,
                "Qwen2.5-7B-Instruct; " + get(n - 1)["text"].strip(),
                ["Learning rate", "Rollout n", "Stopping steps"] + ENVS + ["Avg"],
                v,
            )
    for n in [574, 575, 576, 577]:
        v = lines(n)
        cond = v[0]
        for x in chunks(v[1:], 4):
            row(8, n, cond + "; Method " + x[0], ENVS[2:], x[1:])
    for v in chunks(lines(581), 4):
        row(
            9,
            581,
            "REINFORCE++; BabyAI; " + v[0],
            ["Test easy", "Test hard", "Test all"],
            v[1:],
        )
    for n in [586, 587, 588]:
        v = lines(n)
        cond = v[0]
        for x in chunks(v[1:], 8):
            row(
                10,
                n,
                "Qwen2.5-7B-Instruct; " + cond + "; Method " + x[0],
                ENVS + ["Delta Held-In", "Delta Held-Out"],
                x[1:],
            )
    row(11, 649, "Qwen2.5-7B-Instruct; base model", ENVS, lines(649)[1:])
    for n in range(650, 655):
        v = lines(n)
        row(
            11,
            n,
            "Qwen2.5-7B-Instruct; upstream " + v[0] + "; no downstream",
            ENVS,
            v[1:6],
        )
        for x in chunks(v[6:], 6):
            row(
                11,
                n,
                "Qwen2.5-7B-Instruct; upstream " + v[0] + "; downstream " + x[0].lstrip("+ "),
                ENVS,
                x[1:],
            )
    # Stable IDs, ordering by page (within-page original order stays unchanged).
    paper["blocks"] = sorted(blocks + added, key=lambda b: b["page"])
    paper.update(
        authors=AUTHORS,
        year=2026,
        source=URL,
        version="ICML 2026, PMLR 306:137948–137970; supplied 23-page PDF, SHA256 recorded",
    )
    paper["limitations"] = [
        "All original text and original bid retained. Normalized representations duplicate source rows; source_bid points to original.",
        "Explicit section labels for body and appendices; floating figures use grouped labels where exact section is ambiguous.",
        "Tables 1–11 have normalized rows; figures retain extracted labels/captions, not inferred graphical values. No OCR.",
    ]
    return paper
