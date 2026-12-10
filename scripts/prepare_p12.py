"""Reproduce P12 from its PDF without modifying inputs or annotations."""

import argparse
import hashlib
import json
from pathlib import Path

import pymupdf

TITLE = "ReTRE: Benchmarking LLM Transfer Robustness with Structure-Preserving Variants"
AUTHORS = [
    "ZhongDong Li",
    "Weijie Shi",
    "Yue Cui",
    "Haolun Ma",
    "Yuanjun Liu",
    "Jiawei Li",
    "An Liu",
    "Jia Zhu",
    "Jiajie Xu",
]
ROOT = Path(__file__).resolve().parents[1]
SECTIONS = {
    1: "Front matter / Introduction",
    2: "Introduction / Related Work",
    3: "Related Work / Method",
    4: "Method",
    5: "Method / Experiments",
    6: "4.2 Main Results / 4.3 Post-training",
    7: "4.2–4.4 Experiments",
    8: "4.4 Natural Science / Conclusion / Limitations",
    9: "References",
    10: "Appendix",
    11: "Appendix: Human Evaluation",
    12: "Appendix: Results and Human Evaluation",
}
TABLES = {7: [(1, 7), (2, 3)], 8: [(3, 7)], 12: [(4, 4), (5, 3), (6, 5), (7, 8)]}


def extract(path):
    doc = pymupdf.open(path)
    blocks = []
    extra = []
    pages = []
    for number, page in enumerate(doc, 1):
        table_index = 0
        raw = page.get_text("blocks")
        pages.append(
            {
                "page": number,
                "text_chars": len(page.get_text()),
                "embedded_images": len(page.get_images()),
            }
        )
        for item in raw:
            t = item[4].strip()
            if not t:
                continue
            b = {
                "bid": f"b{len(blocks) + 1:04d}",
                "kind": "caption" if t.startswith(("Figure ", "Table ")) else "text",
                "section": SECTIONS[number],
                "page": number,
                "bbox": list(item[:4]),
                "text": t,
            }
            blocks.append(b)
            if number in TABLES and t.startswith(("Model\nOriginal\n", "Transfer\nDataset\n")):
                idx, count = TABLES[number][table_index]
                table_index += 1
                width = 8 if idx == 7 else 6
                x = t.splitlines()
                cols = x[:width]
                assert len(x) == width * (count + 1), (number, idx, len(x))
                for i in range(width, len(x), width):
                    row = x[i : i + width]
                    extra.append(
                        {
                            "kind": "table",
                            "section": SECTIONS[number],
                            "page": number,
                            "bbox": b["bbox"],
                            "label": f"Table {idx}",
                            "source_bid": b["bid"],
                            "representation": "normalized_row_from_pdf",
                            "text": f"Table {idx}. "
                            + "; ".join(f"{k} = {v}" for k, v in zip(cols, row)),
                        }
                    )
        assert table_index == len(TABLES.get(number, [])), number
    for b in extra:
        b["bid"] = f"b{len(blocks) + 1:04d}"
        blocks.append(b)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    paper = {
        "paper_id": "P12",
        "title": TITLE,
        "source_pdf": "12.pdf",
        "source_sha256": sha,
        "extractor": "PyMuPDF " + pymupdf.__version__,
        "page_count": len(doc),
        "extraction_pages": pages,
        "limitations": [
            "All nonempty extracted text blocks preserved, including references and floating figures.",
            "Tables 1–7 normalized; original cells and row order retained.",
            "Section labels use page ranges and are coarse for mixed-column pages. No OCR of raster figures.",
        ],
        "blocks": blocks,
    }
    doc.close()
    return paper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/prepared_papers"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paper = extract(ROOT / "12.pdf")
    (args.out / "P12.json").write_text(
        json.dumps(paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("P12", paper["page_count"], "pages;", len(paper["blocks"]), "blocks")


if __name__ == "__main__":
    main()
