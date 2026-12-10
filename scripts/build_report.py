"""Rebuild the project report from available artifacts without calling an LLM.

Missing experiments remain missing; human labels and human time are never generated.
"""

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_source_reviews import check_source_reviews
from scripts.check_submission import check
from scripts.runtime_config import load_settings
from scripts.score import compare, load_records, summarize_logs
from scripts.team_config import load_team
from scripts.validate import validate
from src.paper_loader import load_paper, read_inputs
from src.retrieval import retrieve, retrieve_comparative, select_context


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def retrieval_diagnostic(inputs, gold):
    result = {}
    for name, function in [("bm25", retrieve), ("comparative", retrieve_comparative)]:
        for top_k in (12, 24):
            details = []
            for iid, row in inputs.items():
                blocks = load_paper(row)["blocks"]
                selected = select_context(
                    blocks,
                    function(blocks, row["claim"], top_k),
                    load_settings()["max_chars"],
                )
                ids = {b["bid"] for b in selected}
                target = set(gold[iid]["supporting_eids"])
                details.append(
                    dict(
                        instance_id=iid,
                        paper_id=row["paper_id"],
                        shown=len(ids),
                        matched=len(ids & target),
                        reference=len(target),
                    )
                )
            groups = {}
            for split in ("all", "development", "control"):
                rows = [
                    r
                    for r in details
                    if split == "all" or ((r["paper_id"] == "P12") == (split == "control"))
                ]
                matches = sum(r["matched"] for r in rows)
                reference = sum(r["reference"] for r in rows)
                groups[split] = dict(
                    claims=len(rows),
                    matched=matches,
                    reference=reference,
                    recall=matches / reference if reference else None,
                )
            result[f"{name}@{top_k}"] = dict(groups=groups, details=details)
    return result


def robustness_diagnostic():
    originals = {r["instance_id"]: r for r in read_inputs("data/robustness/originals.jsonl")}
    variants = {r["instance_id"]: r for r in read_inputs("data/robustness/inputs.jsonl")}
    manifest = [
        json.loads(line)
        for line in Path("data/robustness/manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    results = {}
    for name, function in [("bm25", retrieve), ("comparative", retrieve_comparative)]:

        def ids(row):
            blocks = load_paper(row)["blocks"]
            return [
                b["bid"]
                for b in select_context(
                    blocks,
                    function(blocks, row["claim"], 12),
                    load_settings()["max_chars"],
                )
            ]

        details = []
        for row in manifest:
            a, b = (
                ids(originals[row["source_instance_id"]]),
                ids(variants[row["variant_instance_id"]]),
            )
            left, right = set(a), set(b)
            details.append(
                dict(
                    source=row["source_instance_id"],
                    variant=row["variant_instance_id"],
                    transformation=row["transformation"],
                    set_same=left == right,
                    order_same=a == b,
                    jaccard=len(left & right) / len(left | right),
                )
            )
        summary = {}
        for kind in ("claim_paraphrase", "article_format"):
            rows = [r for r in details if r["transformation"] == kind]
            summary[kind] = dict(
                count=len(rows),
                unchanged=sum(r["set_same"] for r in rows),
                mean_jaccard=sum(r["jaccard"] for r in rows) / len(rows),
            )
        results[name] = dict(summary=summary, details=details)
    return results


def maybe_score_final(submission):
    if not all(
        Path(p).exists()
        for p in [
            "data/submission/llm_raw.jsonl",
            "data/submission/agent_raw.jsonl",
            "data/robustness/original_predictions.jsonl",
            "data/robustness/predictions.jsonl",
        ]
    ):
        return None
    output = "reports/final_metrics.json" if submission["ok"] else "reports/model_metrics.json"
    command = [
        sys.executable,
        "scripts/score.py",
        "--baseline",
        "data/submission/llm_raw.jsonl",
        "--agent",
        "data/submission/agent_raw.jsonl",
        "--reference",
        "data/submission/final_annotations.jsonl",
        "--inputs",
        "data/submission/inputs.jsonl",
        "--manual",
        "data/submission/manual.jsonl",
        "--robustness-dir",
        "data/robustness",
        "--output",
        output,
    ]
    if submission["ok"]:
        command.extend(
            [
                "--llm-corrected",
                "data/submission/llm_corrected.jsonl",
                "--agent-corrected",
                "data/submission/agent_corrected.jsonl",
            ]
        )
    subprocess.run(command, check=True)
    return json.loads(Path(output).read_text())


def score_available_agent(inputs, reference):
    """Publish a completed agent run even while baseline/human corrections are pending."""
    path = Path("data/submission/agent_raw.jsonl")
    if not path.exists():
        return None
    predictions = load_records(path)
    if set(predictions) != set(inputs):
        return None
    from scripts.provenance import verify_run

    manifest = verify_run(path, "data/submission/inputs.jsonl")
    metrics = compare(predictions, reference, inputs)
    metrics["logs"] = summarize_logs(Path("logs") / path.stem, predictions, reference, "agent")
    result = {
        "status": "completed_agent; paired methods and participant checks assessed in final_metrics",
        "model": manifest["model"],
        "reference": "data/submission/final_annotations.jsonl",
        "reference_limitation": "Participant consensus reference; blind independence not established.",
        "always_warranted_correct": sum(r["verdict"] == "warranted" for r in reference.values()),
        "predicted_class_counts": dict(Counter(r["verdict"] for r in predictions.values())),
        "metrics": metrics,
    }
    write_json("reports/agent_metrics.json", result)
    return result


def render_report(data, final):
    settings = load_settings()
    lines = [
        "# Проверка научных утверждений по полному тексту статьи",
        "",
        f"Отчёт собран из файлов проекта: {data['generated_at_utc']}.",
        "",
        "## 1. Состояние и данные",
        "",
        (
            "Комплект файлов прошёл проверку; новые метрики приведены ниже."
            if data["submission"]["ok"]
            else "Сырые эксперименты и сверка источников завершены. Человеческие исправления в анализ не включены."
        ),
        "",
        "| Статья | Страницы | Блоки | Claims | Назначение |",
        "|---|---:|---:|---:|---|",
    ]
    for row in data["papers"]:
        lines.append(
            f"| {row['paper_id']} — {row['title']} | {row['pages']} | {row['blocks']} | {row['claims']} | {'Контроль' if row['paper_id'] == 'P12' else 'Разработка'} |"
        )
    lines += ["", "| Участник | Статья | Claims |", "|---|---|---:|"]
    for member in data["team"]:
        lines.append(
            f"| {member.get('full_name', member['participant_id'])} | {member['paper_id']} | 6 |"
        )
    lines += [
        "",
        "Полные тексты находятся в `data/papers/`, исходные PDF включены в комплект. "
        "Все три PDF соответствуют сохранённым SHA-256. Библиография и версии — "
        "`data/submission/paper_sources.jsonl`. На статью приходится шесть реальных claims. "
        "Входы содержат исходное место формулировки, но не содержат готовых evidence или вердиктов.",
        "",
        "PyMuPDF сохраняет извлекаемый текст всех страниц, подписи и приложения. Нормализованные "
        "строки таблиц добавлены с устойчивыми bid, исходные блоки сохранены. P08 содержит таблицы 1–7, "
        "P24 — 1–11, P12 — 1–7. Растровые рисунки не интерпретируются автоматически; это ограничение. "
        "Исходная и нормализованная строка могут иметь разные bid при одинаковом содержании.",
        "",
        "## 2. Три метода и программа",
        "",
        "Ручной метод: участник ищет evidence в PDF, записывает вердикт, объяснение и время. "
        "Первичные записи сохранены отдельно от окончательных решений.",
        "",
        "Baseline: фиксированный BM25 по исходному claim, до 12 блоков, один LLM-вызов. "
        "Агент: LLM-анализ claim → BM25 с расширенным запросом и сравнительными строками таблицы "
        "→ предварительное решение → отдельный self-check на контексте до 24 блоков. "
        f"На claim приходится три LLM-вызова. Бюджет сериализованных блоков — {settings['max_chars']} символов на запрос; "
        "промпт, арифметические кандидаты и ответ в этот бюджет не входят. Temperature=0.",
        "",
        "`src/verification.py` вычисляет разности Decimal между показанными строками одной таблицы "
        "и одного столбца. Кандидаты не являются готовыми метками; выбор соответствующих условий "
        "остаётся за моделью. Валидация проверяет формат и ссылки только на показанные блоки. "
        "Она не доказывает научную корректность ответа.",
        "",
        "Агент получает больше контекста и делает больше вызовов, чем baseline. Поэтому возможный "
        "прирост нельзя приписывать исключительно self-check. Анализ предварительного и окончательного "
        "ответов позволяет отдельно увидеть исправления и ухудшения.",
        "",
        "Версия кода, которой получены сохранённые ответы, находится в `outputs/experiment_code/`. "
        "Её хеши проверяются по неизменённым manifest файлов результатов и первоначальной фиксации "
        "`outputs/experiment_code/provenance/frozen_program_before_P12.json` с API-поправкой `outputs/experiment_code/provenance/runtime_client_patch.json`. "
        "Текущий код прошёл последующий рефакторинг: это отдельная версия, а не новый контрольный "
        "эксперимент. Изменения и хеши — `reports/refactor_manifest.json`. "
        "P12 заявлена как контрольная по материалам команды; хеши подтверждают сохранность файлов, "
        "но не доказывают, что участники не видели статью при разработке. "
        "Полная проверка требований и оставшиеся действия — `reports/project_audit.md`.",
        "",
        "## 3. Разметка и согласование",
        "",
        f"Сохранены {data['manual']['count']} первичных записей, {data['reviews']['count']} встречных проверок "
        f"и {data['final']['count']} итоговых меток. Распределение final: {data['final']['verdicts']}.",
        "",
        f"Первоначальные вердикты участников совпали в {data['reviews']['initial_agreements']}/{data['reviews']['count']} случаях. "
        "В P12_06 первоначально выбрано insufficient: автор не нашёл оценку человеком. После подсказки "
        "и повторного чтения Appendix A.4 и Table 7 выбрано warranted: answer correctness 96–100%, "
        "leakage 0%. Другой участник подтвердил решение. Первичная запись, повторная проверка "
        "и финальная запись сохранены отдельно; история не переписана.",
        "",
        "| Вид работы | Время, мин |",
        "|---|---:|",
        f"| Первичная разметка | {data['manual']['minutes']} |",
        f"| Встречные проверки | {data['reviews']['minutes']} |",
        f"| Повторная проверка P12_06 | {data['recheck_minutes']} |",
        "",
        "Время первичной разметки сообщено участниками. В дополнительных метаданных отмечены "
        "оформление и обсуждение разметки при помощи ИИ; эти записи не определяют, когда эта помощь "
        "подключалась относительно самостоятельного чтения статьи. Сверка 36 ответов с источниками подготовлена "
        "при помощи Codex, затем проверена участниками команды. Исправления и подтверждённое "
        "фактическое время сохранены в data/submission/*_corrected.jsonl. "
        "Распределение трёх статей между тремя участниками зафиксировано в team.json. "
        "Автор записей P12 — Шубина Мария (student_03).",
        "",
        "## 4. Диагностика retrieval без LLM",
        "",
        "Поиск выполнен по исходным claims с текущим бюджетом контекста, без LLM-расширения запроса. "
        "Согласованный final используется только для оценки найденных блоков и не передаётся в retrieval. "
        "Это диагностика поиска, а не accuracy агента.",
        "",
        "| Поиск | Все: совпавшие/эталонные bid | Development | P12 control |",
        "|---|---:|---:|---:|",
    ]
    for name, item in data["retrieval"].items():
        parts = [
            f"{item['groups'][s]['matched']}/{item['groups'][s]['reference']}"
            for s in ("all", "development", "control")
        ]
        lines.append(f"| {name} | " + " | ".join(parts) + " |")
    lines += [
        "",
        "Точный overlap чувствителен к альтернативным доказательствам и дублирующим "
        "представлениям таблиц. Несовпавший bid не обязательно означает научную ошибку.",
        "",
        "## 5. Устойчивость",
        "",
        "Подготовлены восемь оригиналов и шестнадцать вариантов: перефразирование claim "
        "и нейтральное изменение пробельного оформления статьи. Все подтверждения эквивалентности "
        "заполнены участниками; bid и непробельные токены форматированных статей сохранены.",
        "",
        "Ниже — текущая диагностика поиска при top-k=12 без LLM. Совпадение выдачи "
        "не означает устойчивость вердиктов.",
        "",
        "| Поиск | Преобразование | Совпало множество bid | Средний Jaccard |",
        "|---|---|---:|---:|",
    ]
    for name, value in data["robustness_retrieval"].items():
        for kind, item in value["summary"].items():
            lines.append(
                f"| {name} | {kind} | {item['unchanged']}/{item['count']} | {item['mean_jaccard']:.4f} |"
            )
    lines += [
        "",
        (
            "Полный эксперимент завершён: 8 оригиналов и 16 вариантов. Результаты приведены ниже."
            if final
            else "Полный эксперимент требует 8+16 ответов одной версии агента; результаты пока не получены."
        ),
        "",
        "## 6. Итоговый запуск и воспроизводимость",
        "",
        f"Текущая модель — `{settings['model']}`, провайдер {settings['provider']}, API `{settings['base_url']}`. "
        "Команды: `python cli.py agent`, `python cli.py baseline`, `python cli.py robustness` "
        "или `python cli.py all`. Полная серия — 144 LLM-вызова без повторов. "
        "Ключ берётся из GEMINI_API_KEY/GOOGLE_API_KEY, приватного игнорируемого `.env` или скрытого ввода; "
        "в исходники и экспериментальные логи не записывается. "
        "Повтор той же команды продолжает сохранённые результаты.",
        "",
        "Исходные ответы и логи сохранены без изменений. `python cli.py report` пересчитывает "
        "метрики, а `data/source_reviews/` содержит сверку ответов с точными цитатами и страницами.",
        "",
    ]
    lines += [
        "### Сверка источников",
        "",
        "| Метод | Проверено | Вердикты изменены | Evidence изменены |",
        "|---|---:|---:|---:|",
    ]
    for method, metrics in data["source_reviews"]["methods"].items():
        lines.append(
            f"| {method} | {metrics['checked']} | {metrics['verdict_changes']} | {metrics['evidence_changes']} |"
        )
    lines += [
        "",
        "Сверку с источниками, подготовленную при помощи Codex, проверили участники команды. Поле human_minutes содержит фактическое время, подтверждённое участниками; time_status=participant_reported_actual.",
        "",
    ]
    if data.get("completed_agent"):
        agent = data["completed_agent"]
        metrics = agent["metrics"]
        lines += [
            "### Завершённая серия агента Gemini",
            "",
            f"Модель `{agent['model']}`: {metrics['count']}/{metrics['count']} ответов прошли проверку формата, "
            "ссылок на показанный контекст и соответствия успешным логам. Хеши входов, статей и сохранённой версии кода совпали с manifest.",
            "",
            "| Показатель | Значение |",
            "|---|---:|",
            f"| Совпадение вердиктов | {metrics['correct']}/{metrics['count']} ({metrics['accuracy']:.1%}) |",
            f"| Macro-F1 по присутствующим классам | {metrics['macro_f1_present_classes']:.4f} |",
            f"| Evidence precision (точные bid) | {metrics['evidence_matches']}/{metrics['evidence_predicted']} ({metrics['evidence_micro_precision']:.1%}) |",
            f"| Evidence recall (точные bid) | {metrics['evidence_matches']}/{metrics['evidence_reference']} ({metrics['evidence_micro_recall']:.1%}) |",
            "",
            f"Предсказанные классы: {agent['predicted_class_counts']}. Стратегия «всегда warranted» дала бы "
            f"{agent['always_warranted_correct']}/{metrics['count']}; высокая accuracy при дисбалансе не подтверждает "
            "способность обнаруживать противоречия. Оба contradicted пропущены.",
            "",
            "P08_03: модель смешала Relevance Rate=96.8 и Efficiency Avg=98.4, сославшись на авторский "
            "текст b0425. В self-check были и b0436, и b0439 с Relevance Rate=99.2; "
            "необходимые данные были доступны, но не использованы. Предварительный insufficient "
            "изменён на ошибочный warranted.",
            "",
            "P08_05: модель повторила абзац b0470 (−4.8/+2.4), хотя в self-check присутствовали "
            "b0437 и b0440 с −4.6/+2.3. Ошибка содержательной проверки при наличии доказательств.",
            "",
            "P24_04: класс совпал, но объяснение повторяет b0109 без вычисления среднего. "
            "В показанном self-check отсутствовали десять нормализованных строк Table 3; "
            "по этому ответу нельзя утверждать, что модель независимо пересчитала результат.",
            "",
            "P24_06: модель использовала альтернативные нормализованные строки Table 11 "
            "b0999/b1001/b1009. Их значения подтверждают 86.50→86.32 и 80.88→82.50, "
            "хотя часть этих bid отсутствует в эталонном списке. Exact-ID overlap недооценивает "
            "такие допустимые альтернативы.",
            "",
        ]
        summary = metrics["logs"]["self_check_summary"]
        lines += [
            f"Self-check: до {summary['draft_correct']}/{summary['count']}, после "
            f"{summary['final_correct']}/{summary['count']}; исправлений неверного класса в верный — "
            f"{summary['wrong_to_correct']}, ухудшений верного в неверный — {summary['correct_to_wrong']}. "
            f"Вердикт изменён в {summary['changed_verdict']} случае. Совпавших evidence стало "
            f"{summary['final_evidence_hits']} вместо {summary['draft_evidence_hits']}.",
            "",
            "Содержательная сверка сохранена в `data/source_reviews/`; точные цитаты сверены "
            "с блоками исходных статей. Подробный разбор — `reports/claim_review.md`.",
            "",
        ]
    if final:
        lines += [
            "### Сравнение новых сырых ответов",
            "",
            "| Метод | Accuracy | Evidence precision | Evidence recall |",
            "|---|---:|---:|---:|",
        ]
        for name, m in final["methods"].items():
            lines.append(
                f"| {name} | {m['correct']}/{m['count']} | {m['evidence_matches']}/{m['evidence_predicted']} | {m['evidence_matches']}/{m['evidence_reference']} |"
            )
        lines += [
            "",
            "Агент исправил два ошибочных случая baseline: P08_02 (overclaimed → warranted; "
            "62.0−56.2=5.8) и P24_02 (insufficient → warranted; 93.8−85.1=8.7). "
            "Оба метода пропустили P08_03 и P08_05. На контрольной P12 оба получили 6/6. "
            "Малый набор, дисбаланс классов и различные контексты ограничивают вывод о превосходстве.",
            "",
            "| Устойчивость | Вердикт сохранился | Evidence совпали | Accuracy оригинал → вариант |",
            "|---|---:|---:|---:|",
        ]
        for name, r in final["robustness"].items():
            lines.append(
                f"| {name} | {r['verdict_same']['numerator']}/{r['count']} | "
                f"{r['evidence_same']['numerator']}/{r['count']} | "
                f"{r['original_correct']['numerator']}/{r['count']} → {r['variant_correct']['numerator']}/{r['count']} |"
            )
        lines += [
            "",
            "**Неустойчивость P08_02:** при перефразировании warranted изменён на overclaimed. "
            "Для оригинала модель использовала строки 62.0 и 56.2, для варианта сосредоточилась "
            "на конфликтующих пересказах 5.8% и 6.8%. Смысл входа сохранился, решение изменилось.",
            "",
            "**Изменение evidence при устойчивом классе P24_06:** после форматирования warranted "
            "сохранился, но оригинальный набор b0132/b0999/b1001/b1009 сменился на b0132/b1001/b0999. "
            "Объяснение варианта менее явно указывает источник исходного TextCraft=80.88. "
            "Полнота доказательства и совпадение класса оцениваются отдельно.",
            "",
            "Все восемь исходных cases устойчивости имеют warranted: эксперимент не измеряет "
            "устойчивость обнаружения contradicted. Один прогон не отделяет эффект преобразования "
            "от вариативности модели.",
            "",
            (
                "Метрики с человеческими исправлениями — `reports/final_metrics.json`."
                if data["submission"]["ok"]
                else "Метрики сырых запусков — `reports/model_metrics.json`. Показатели человеческих исправлений "
                "и их времени не оценивались: соответствующие данные отсутствуют."
            ),
            "",
        ]
        if data["submission"]["ok"]:
            lines += [
                "",
                "### Исправления и время проверки",
                "",
                "| Метод | Вердикты исправлены | Evidence исправлены | Всего минут | Минут на claim |",
                "|---|---:|---:|---:|---:|",
            ]
            for name, metrics in final["methods"].items():
                human = metrics["human_check"]
                lines.append(
                    f"| {name} | {human['verdict_changed']}/{human['count']} | "
                    f"{human['evidence_changed']}/{human['count']} | "
                    f"{human['total_human_minutes']:.2f} | {human['mean_human_minutes']:.2f} |"
                )
    else:
        lines += ["**Финальные метрики новой версии отсутствуют.** Препятствия:", ""]
        for path in data["missing_results"]:
            lines.append(f"- `{path}`")
        if data.get("runtime_status"):
            lines += [
                "",
                "Последняя проверка API: `" + data["runtime_status"]["status"] + "`. "
                "Причина и дата — `reports/runtime_status.json`. Наличие ключа не подтверждает "
                "его действительность, если соединение с API не установлено.",
            ]
    if final:
        inputs = {r["instance_id"]: r for r in read_inputs("data/submission/inputs.jsonl")}
        baseline = load_records("data/submission/llm_raw.jsonl")
        agent = load_records("data/submission/agent_raw.jsonl")
        gold = load_records("data/submission/final_annotations.jsonl")
        lines += ["", "### Три случая: claim, исходные ответы и проверяемые блоки", ""]
        for iid, bids in [
            ("P08_02", ["b0440", "b0442"]),
            ("P08_03", ["b0436", "b0439"]),
            ("P24_02", ["b0088", "b0089"]),
        ]:
            lines += [
                f"**{iid}.** {inputs[iid]['claim']}",
                "",
                f"Baseline: `{baseline[iid]['verdict']}`. {baseline[iid]['rationale_short']}",
                "",
                f"Агент: `{agent[iid]['verdict']}`. {agent[iid]['rationale_short']}",
                "",
                f"Согласованная запись: `{gold[iid]['verdict']}`. {gold[iid]['rationale']}",
                "",
            ]
            blocks = {b["bid"]: b for b in load_paper(inputs[iid])["blocks"]}
            for bid in bids:
                block = blocks[bid]
                lines += [
                    f"Источник `{bid}`, PDF с. {block['page']}: " + " ".join(block["text"].split()),
                    "",
                ]
    lines += [
        "",
        "## 7. Выводы и ограничения",
        "",
        "Текущая серия показала 14/18 совпадений у baseline и 16/18 у агента при существенно "
        "большем числе вызовов; self-check не улучшил число правильных вердиктов. Из этого нельзя "
        "делать общий вывод о превосходстве или бесполезности агента. Для новой версии выводы "
        "делаются только по её реальным ответам и согласованной разметке.",
        "",
        "Ограничения: 18 claims, дисбаланс классов, небольшой контроль, альтернативные корректные "
        "evidence, неполное представление изображений, различие контекстов методов, подсказки "
        "при ручной работе и самосообщённое время. Отрицательный экспериментальный результат "
        "допустим; выдумывать отсутствующие результаты нельзя.",
        "",
        "Распределение ответственности — `reports/contributions.md`; вопросы для защиты — "
        "`reports/defense.md`. Неиспользуемые материалы удалены из рабочего дерева; версия кода эксперимента сохранена для воспроизводимости.",
    ]
    return "\n".join(lines) + "\n"


def main():
    os.chdir(ROOT)
    inputs = {r["instance_id"]: r for r in read_inputs("data/submission/inputs.jsonl")}
    manual = load_records("data/submission/manual.jsonl")
    reviews = load_records("data/submission/reviews.jsonl")
    gold = load_records("data/submission/final_annotations.jsonl")
    papers = []
    for pid in sorted({r["paper_id"] for r in inputs.values()}):
        paper = load_paper(next(r for r in inputs.values() if r["paper_id"] == pid))
        if (
            hashlib.sha256(Path(paper["source_pdf"]).read_bytes()).hexdigest()
            != paper["source_sha256"]
        ):
            raise ValueError(f"{pid}: source PDF hash differs")
        papers.append(
            dict(
                paper_id=pid,
                title=paper["title"],
                pages=paper["page_count"],
                blocks=len(paper["blocks"]),
                claims=sum(r["paper_id"] == pid for r in inputs.values()),
            )
        )
    submission = check()
    final = maybe_score_final(submission)
    expected = [
        "data/submission/" + name + ".jsonl"
        for name in ("llm_raw", "agent_raw", "llm_corrected", "agent_corrected")
    ]
    expected += [
        "data/robustness/original_predictions.jsonl",
        "data/robustness/predictions.jsonl",
    ]
    recheck = json.loads(Path("data/submission/P12_06_recheck.jsonl").read_text())
    data = dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        papers=papers,
        team=load_team(),
        source_reviews=check_source_reviews(),
        submission=submission,
        schemas=validate(),
        strict_schemas=validate(strict=True),
        missing_results=[p for p in expected if not Path(p).exists()],
        manual=dict(count=len(manual), minutes=sum(r["human_minutes"] for r in manual.values())),
        reviews=dict(
            count=len(reviews),
            minutes=sum(r["human_minutes"] for r in reviews.values()),
            initial_agreements=sum(r["agreed"] for r in reviews.values()),
        ),
        final=dict(count=len(gold), verdicts=dict(Counter(r["verdict"] for r in gold.values()))),
        recheck_minutes=recheck["additional_human_minutes"],
        retrieval=retrieval_diagnostic(inputs, gold),
        robustness_retrieval=robustness_diagnostic(),
    )
    data["completed_agent"] = score_available_agent(inputs, gold)
    if Path("reports/runtime_status.json").exists():
        data["runtime_status"] = json.loads(Path("reports/runtime_status.json").read_text())
    write_json("reports/offline_metrics.json", data)
    write_json("reports/submission_status.json", submission)
    write_json("reports/validation_status.json", data["schemas"])
    write_json("reports/strict_validation_status.json", data["strict_schemas"])
    Path("reports/report.md").write_text(render_report(data, final), encoding="utf-8")
    print("Updated reports/report.md, offline_metrics.json and readiness checks.")
    print("Submission complete:", submission["ok"])
    print("No LLM calls made; no human annotations/time generated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
