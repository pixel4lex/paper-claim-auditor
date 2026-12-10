"""Team responsibilities, independent of the authorship stored in earlier records."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_team(path=None):
    path = Path(path) if path else ROOT / "data/submission/team.json"
    members = json.loads(path.read_text(encoding="utf-8"))["members"]
    if len(members) not in (2, 3):
        raise ValueError("В команде должно быть 2–3 участника")
    ids = [m["participant_id"] for m in members]
    papers = [m["paper_id"] for m in members]
    if len(set(ids)) != len(ids) or len(set(papers)) != len(papers):
        raise ValueError("Участники и закреплённые статьи должны быть различны")
    if any(not isinstance(value, str) or not value.strip() for value in ids + papers):
        raise ValueError("Участники и статьи должны иметь непустые ID")
    if sorted(m["review_paper_id"] for m in members) != sorted(papers):
        raise ValueError("Каждой статье нужен второй проверяющий")
    if any(m["paper_id"] == m["review_paper_id"] for m in members):
        raise ValueError("Нельзя назначить участнику проверку собственной статьи")
    return members
