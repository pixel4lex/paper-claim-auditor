"""Lossless augmentation of P08 tables; original bids/text/page preserved."""

import copy


def enrich(paper):
    p = copy.deepcopy(paper)
    if p.get("participant1_enriched"):
        return p
    blocks = p["blocks"]
    by = {b["bid"]: b for b in blocks}
    # Exact section markers in the original extraction, not inferred claim IDs.
    anchors = [
        (6, "1. Introduction"),
        (160, "2. Dataset Curation"),
        (161, "2.1. Data Composition and Categorization"),
        (219, "2.2. Data Annotation and Review"),
        (222, "3. CoT Evaluation Strategy"),
        (224, "3.1. CoT Quality Evaluation"),
        (326, "3.2. CoT Robustness Evaluation"),
        (371, "3.3. CoT Efficiency Evaluation"),
        (388, "4. Experiments"),
        (390, "4.1. Experiment Setup"),
        (421, "4.2. Quantitative Results"),
        (472, "5. Conclusion"),
        (480, "References"),
        (565, "Appendix A. Related Work"),
        (576, "Appendix B. More Evaluation Details"),
        (612, "Appendix C. More Dataset Details"),
        (680, "Appendix D. More Experiment Details"),
        (691, "Appendix E. Error Analysis"),
        (838, "Appendix F. More Qualitative Examples"),
        (1222, "Appendix G. Detailed Evaluation Setup"),
    ]
    for b in blocks:
        i = int(b["bid"][1:])
        b["section"] = next((name for n, name in reversed(anchors) if i >= n), "Front matter")
        # Floating tables at the top of a page belong to their own section.
        if 212 <= i <= 217:
            b["section"] = "2.1. Data Composition and Categorization"
        if 430 <= i <= 446 or 447 <= i <= 471:
            b["section"] = "4.2. Quantitative Results"
        if 647 <= i <= 677:
            b["section"] = "Appendix C.2. Preliminary Categorization Result"
        if b["page"] == 1 and i < 6:
            b["section"] = "Front matter"
    n = max(int(b["bid"][1:]) for b in blocks)
    extra = []

    def add(src, label, text):
        nonlocal n
        n += 1
        s = by[src]
        extra.append(
            {
                "bid": f"b{n:04d}",
                "kind": "table",
                "section": s["section"],
                "page": s["page"],
                "label": label,
                "bbox": s["bbox"],
                "text": label + ". " + text,
                "source_bid": src,
                "representation": "normalized_row_from_pdf",
            }
        )

    for i in range(213, 217):
        bid = f"b{i:04d}"
        x = by[bid]["text"].splitlines()
        assert len(x) % 2 == 0
        # Preserve subgroups, since multiple-choice / free-form recur.
        group = ""
        for k, v in zip(x[::2], x[1::2]):
            if k.startswith("- Reasoning questions"):
                group = "Reasoning questions"
            elif k.startswith("- Perception questions"):
                group = "Perception questions"
            elif k not in ("Multiple-choice questions", "Free-form questions"):
                group = ""
            add(
                bid,
                "Table 1",
                (
                    group + "; "
                    if group and k in ("Multiple-choice questions", "Free-form questions")
                    else ""
                )
                + k
                + " = "
                + v,
            )
    cols = [
        f"{cat} {m}"
        for cat in ("General Scenes", "Space-Time", "OCR", "Math", "Science", "Logic")
        for m in (
            ("Quality", "Robustness", "Efficiency")
            if cat in ("General Scenes", "Space-Time", "OCR")
            else ("Quality", "Efficiency")
        )
    ]
    count = 0
    for i in range(451, 468):
        if i == 463:
            continue
        bid = f"b{i:04d}"
        x = by[bid]["text"].splitlines()
        width = 1 + len(cols)
        assert len(x) % width == 0
        for j in range(0, len(x), width):
            row = x[j : j + width]
            add(
                bid,
                "Table 3",
                row[0] + "; " + "; ".join(f"{k} = {v}" for k, v in zip(cols, row[1:])),
            )
            count += 1
    assert count == 17
    cols = by["b0671"]["text"].splitlines()
    assert len(cols) == 8
    keys = [by[f"b{i:04d}"]["text"].strip() for i in range(649, 671)]
    for name, values in zip(cols[::2], cols[1::2]):
        vals = values.split()
        assert len(vals) == len(keys) == 22
        add(
            "b0671",
            "Table 4",
            name + "; " + "; ".join(f"{k} = {v}" for k, v in zip(keys, vals)),
        )
    for bid, label, keys in [
        ("b0674", "Table 5", by["b0673"]["text"].splitlines()[1:]),
        ("b0677", "Table 6", ["Mathematics", "Physics"]),
        ("b0689", "Table 7", ["Agreement", "Hallucination"]),
    ]:
        x = by[bid]["text"].splitlines()
        width = len(keys) + 1
        assert len(x) == 4 * width
        for j in range(0, len(x), width):
            row = x[j : j + width]
            add(
                bid,
                label,
                row[0] + "; " + "; ".join(f"{k} = {v}" for k, v in zip(keys, row[1:])),
            )
    p["blocks"].extend(extra)
    p["participant1_enriched"] = True
    p["limitations"] = [
        "Original extracted text and IDs retained. Tables 1–7 normalized; Table 2 retains its original normalized rows. Asterisks and missing values retained. Section labels are coarse for floating figures and mixed-column blocks. No OCR of raster figures; consult original PDF."
    ]
    return p
