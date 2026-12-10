"""Извлечение всех текстовых блоков трёх PDF и восстановление таблиц."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pymupdf

# Границы и названия столбцов сверены по изображениям страниц PDF.
TITLES = {
    "P08": "MME-CoT: Benchmarking Chain-of-Thought in Large Multimodal Models for Reasoning Quality, Robustness, and Efficiency",
    "P24": "Does Reinforcement Fine-Tuning Improve Generalization of LLM Agents? An Empirical Study",
}

TABLES = {
    ("P08", 8): (
        100,
        300,
        "Table 2",
        [
            "F1",
            "Precision",
            "Precision Image",
            "Precision Conclusion",
            "Recall",
            "Recall Image",
            "Recall Conclusion",
            "Robustness Avg",
            "Stability",
            "CoT Perception",
            "Direct Perception",
            "Efficacy",
            "CoT Reasoning",
            "Direct Reasoning",
            "Efficiency Avg",
            "Relevance Rate",
            "Relevance Image",
            "Relevance Conclusion",
            "Reflection Quality",
        ],
    ),
    ("P24", 4): (
        90,
        285,
        "Table 2",
        [
            f"{env} {difficulty}"
            for env in ["WebShop", "SearchQA", "TextCraft", "AlfWorld", "BabyAI"]
            for difficulty in ["easy", "hard", "all"]
        ],
    ),
    ("P24", 5): (
        100,
        265,
        "Table 3",
        [
            "WebShop",
            "SearchQA",
            "TextCraft",
            "AlfWorld",
            "BabyAI",
            "Delta Held-In",
            "Delta Held-Out",
            "Delta Overall",
        ],
    ),
}


def clean(text):
    return " ".join(text.split())


def table_rows(page, paper_id, page_number, spec):
    low, high, label, columns = spec
    if paper_id == "P08":
        rows = []
        for block in page.get_text("blocks"):
            if low <= block[1] and block[3] <= high:
                cells = block[4].strip().splitlines()
                if len(cells) == len(columns) + 1:
                    rows.append(
                        (
                            block[:4],
                            cells[0]
                            + "; "
                            + "; ".join(
                                f"{name} = {value}" for name, value in zip(columns, cells[1:])
                            ),
                        )
                    )
        if len(rows) != 17:
            raise ValueError("Не удалось восстановить все 17 строк P08 Table 2")
        return rows
    rows = []
    for block in page.get_text("blocks"):
        text = block[4]
        if low <= block[1] and block[3] <= high and text.startswith("Qwen2.5-"):
            cells = text.strip().splitlines()
            model = cells.pop(0)
            # В этой версии PDF каждая подпись строки и каждое число — отдельная строка.
            width = len(columns) + 1
            if len(cells) != 6 * width:
                raise ValueError(f"Неожиданная структура таблицы {paper_id} {page_number}")
            for i in range(0, len(cells), width):
                values = cells[i : i + width]
                rows.append(
                    (
                        block[:4],
                        model
                        + "; "
                        + values[0]
                        + "; "
                        + "; ".join(
                            f"{name} = {value}" for name, value in zip(columns, values[1:])
                        ),
                    )
                )
    if len(rows) != 12:
        raise ValueError("Не удалось восстановить все 12 строк таблицы P24")
    return rows


def extract(path, paper_id):
    document = pymupdf.open(path)
    blocks = []
    page_counts = []
    for number, page in enumerate(document, 1):
        original = page.get_text("blocks")
        page_counts.append(
            {
                "page": number,
                "text_chars": len(page.get_text()),
                "embedded_images": len(page.get_images()),
            }
        )
        # Сохраняем исходные блоки, включая таблицы, подписи и текст из иллюстраций.
        for item in original:
            text = item[4].strip()
            if not text:
                continue
            kind = "caption" if text.startswith(("Figure ", "Table ")) else "text"
            blocks.append(
                {
                    "bid": f"b{len(blocks) + 1:04d}",
                    "kind": kind,
                    "section": "Unassigned (automatic extraction)",
                    "page": number,
                    "bbox": list(item[:4]),
                    "text": text,
                }
            )
        if (paper_id, number) in TABLES:
            spec = TABLES[(paper_id, number)]
            for bbox, text in table_rows(page, paper_id, number, spec):
                blocks.append(
                    {
                        "bid": f"b{len(blocks) + 1:04d}",
                        "kind": "table",
                        "section": "Results",
                        "page": number,
                        "label": spec[2],
                        "bbox": list(bbox),
                        "text": spec[2] + ". " + text,
                        "representation": "normalized_row_from_pdf",
                    }
                )
    document.close()
    return {
        "paper_id": paper_id,
        "source_pdf": str(path),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "title": TITLES[paper_id],
        "extractor": "PyMuPDF " + pymupdf.__version__,
        "page_count": len(page_counts),
        "extraction_pages": page_counts,
        "limitations": [
            "All available text blocks retained, including references and appendices.",
            "Original table text is retained alongside normalized rows for three tables.",
            "Sections are unassigned unless explicitly known; bbox and page locate the source.",
            "No OCR or interpretation of raster images; figures need human inspection.",
            "Other tables remain in original extracted text order and may require normalization.",
        ],
        "blocks": blocks,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/prepared_papers")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for filename, paper_id in [("8.pdf", "P08"), ("24.pdf", "P24")]:
        paper = extract(ROOT / filename, paper_id)
        paper["source_pdf"] = filename
        if paper_id == "P08":
            from scripts.enrich_p08 import enrich

            paper = enrich(paper)
        if paper_id == "P24":
            from scripts.enrich_p24 import enrich

            paper = enrich(paper)
        (out / f"{paper_id}.json").write_text(
            json.dumps(paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(paper_id, paper["page_count"], "pages;", len(paper["blocks"]), "blocks")
    from scripts.prepare_p12 import extract as extract_p12

    paper = extract_p12(ROOT / "12.pdf")
    (out / "P12.json").write_text(
        json.dumps(paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("P12", paper["page_count"], "pages;", len(paper["blocks"]), "blocks")


if __name__ == "__main__":
    main()
