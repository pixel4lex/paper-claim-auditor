import math

VERDICTS = {"warranted", "overclaimed", "contradicted", "insufficient"}
ISSUES = {
    "numerical_inconsistency",
    "unsupported_generalization",
    "evidence_missing_or_incomplete",
    "comparison_not_supported",
    "mismatched_experimental_conditions",
    "other",
}


def validate_prediction(result, instance_id, allowed_ids):
    if not isinstance(result, dict):
        raise ValueError("Ответ должен быть JSON-объектом")
    required = {
        "instance_id",
        "verdict",
        "confidence",
        "predicted_eids",
        "issue_tags",
        "rationale_short",
    }
    if set(result) != required:
        raise ValueError("Ответ содержит лишние или пропущенные поля")
    if result.get("instance_id") != instance_id:
        raise ValueError("Неверный instance_id")
    if not isinstance(result.get("verdict"), str) or result["verdict"] not in VERDICTS:
        raise ValueError("Неизвестный вердикт")
    confidence = result.get("confidence")
    if (
        type(confidence) not in (int, float)
        or not math.isfinite(confidence)
        or not 0 <= confidence <= 1
    ):
        raise ValueError("confidence должен быть числом от 0 до 1")
    ids = result.get("predicted_eids")
    if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids):
        raise ValueError("predicted_eids должен быть списком строк")
    if len(ids) != len(set(ids)) or not set(ids) <= set(allowed_ids):
        raise ValueError("Повторяющиеся или недоступные ID доказательств")
    if result["verdict"] != "insufficient" and not ids:
        raise ValueError("Для этого вердикта нужны доказательства")
    tags = result.get("issue_tags")
    if not isinstance(tags, list) or any(not isinstance(x, str) or x not in ISSUES for x in tags):
        raise ValueError("Неверные issue_tags")
    if len(tags) != len(set(tags)):
        raise ValueError("Повторяющиеся issue_tags")
    if not isinstance(result.get("rationale_short"), str) or not result["rationale_short"].strip():
        raise ValueError("Нужно объяснение решения")
    return result
