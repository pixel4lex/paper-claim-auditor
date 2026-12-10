import json
from pathlib import Path


def read_inputs(path):
    rows = []
    seen = set()
    with open(path, encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Строка {number}: нужен JSON-объект")
            if isinstance(row.get("claim"), dict):
                nested = row["claim"]
                if "text" not in nested or set(nested) - {
                    "text",
                    "claim_type",
                    "source_location",
                    "scope",
                }:
                    raise ValueError(f"Строка {number}: неверная структура claim")
                row = dict(
                    row,
                    **{k: v for k, v in nested.items() if k != "text"},
                    claim=nested["text"],
                )
            for key in ("instance_id", "paper_id", "article_path", "claim"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"Строка {number}: нужно поле {key}")
            forbidden = {
                "evidence_pack",
                "verdict",
                "supporting_eids",
                "predicted_eids",
                "rationale",
            }
            if forbidden.intersection(row):
                raise ValueError(f"Строка {number}: вход содержит подсказки")
            if row["instance_id"] in seen:
                raise ValueError("Повторяющийся instance_id")
            seen.add(row["instance_id"])
            rows.append(row)
    return rows


def load_paper(row):
    # Относительные пути считаются от каталога запуска проекта.
    paper = json.loads(Path(row["article_path"]).read_text(encoding="utf-8"))
    if not isinstance(paper, dict):
        raise ValueError("Статья должна быть JSON-объектом")
    if paper.get("paper_id") != row["paper_id"]:
        raise ValueError("paper_id входа и статьи различаются")
    if not isinstance(paper.get("title"), str) or not paper["title"].strip():
        raise ValueError("У статьи отсутствует title")
    blocks = paper.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("В статье нет blocks")
    ids = []
    for block in blocks:
        if not isinstance(block, dict):
            raise ValueError("Блок должен быть JSON-объектом")
        for key in ("bid", "kind", "section", "text"):
            if not isinstance(block.get(key), str) or not block[key].strip():
                raise ValueError(f"У блока отсутствует {key}")
        if type(block.get("page")) is not int or block["page"] < 1:
            raise ValueError("Некорректная страница блока")
        if block["kind"] not in {"text", "table", "caption", "heading", "other"}:
            raise ValueError("Неизвестный тип блока")
        ids.append(block["bid"])
    if len(ids) != len(set(ids)):
        raise ValueError("ID блоков должны быть уникальны")
    return paper
