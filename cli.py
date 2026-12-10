"""Command-line entry point for the scientific claim verification project."""

import argparse
import getpass
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.runtime_config import load_settings
from scripts.team_config import load_team
from src.credentials import load_key


def parser_for_cli():
    lock = load_settings()
    parser = argparse.ArgumentParser(
        description="Проверка научных утверждений: запуск и проверка готовности."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for method, description in [
        ("agent", "Запустить агента: 18 claims, до 54 LLM-вызовов"),
        ("baseline", "Запустить baseline: 18 claims, до 18 LLM-вызовов"),
    ]:
        sub = commands.add_parser(method, help=description)
        sub.add_argument("--input", type=Path, default=Path("data/submission/inputs.jsonl"))
        sub.add_argument("--output", type=Path, help="Новый путь для отдельного эксперимента")
        sub.add_argument("--model", default=lock["model"])
        sub.add_argument("--base-url", default=lock["base_url"])
        sub.add_argument("--top-k", type=int, default=lock["top_k"])
        sub.add_argument("--max-chars", type=int, default=lock["max_chars"])
        sub.add_argument(
            "--interval",
            type=float,
            default=4,
            help="Минимум секунд между запросами (4)",
        )
        sub.add_argument("--retries", type=int, default=2, help="Повторы временных HTTP-ошибок (2)")
        sub.add_argument("--logs", type=Path, default=Path("logs"))
        sub.add_argument(
            "--credentials-file",
            type=Path,
            help="Приватный .env или Python-файл с ключом; не копируется",
        )
    for name, description in [
        ("all", "Baseline + agent + устойчивость: до 144 LLM-вызовов"),
        ("robustness", "Устойчивость: 8 оригиналов + 16 вариантов"),
        ("check-api", "Проверить API без вызова модели"),
    ]:
        sub = commands.add_parser(name, help=description)
        sub.add_argument("--credentials-file", type=Path)
    commands.add_parser("status", help="Показать готовность и оставшиеся материалы; без API")
    commands.add_parser("check", help="Проверить код и схемы; без API")
    commands.add_parser("report", help="Пересчитать доступные метрики и собрать отчёт; без API")
    review = commands.add_parser(
        "review", help="Сверить ответы с источниками и сохранить измеренное время"
    )
    review.add_argument("--student", required=True)
    review.add_argument("--paper", choices=["P08", "P24", "P12"])
    return parser, lock


def configure_key(args, parser):
    """Read only the selected provider's implicit private credentials."""
    try:
        key = load_key(args.credentials_file)
    except (OSError, ValueError, SyntaxError):
        if args.credentials_file:
            parser.error("Не удалось прочитать API-ключ из указанного файла.")
        if not sys.stdin.isatty():
            parser.error(
                "Ключ не найден. Задайте GEMINI_API_KEY/GOOGLE_API_KEY или --credentials-file."
            )
        key = getpass.getpass("Ключ Google AI Studio (ввод скрыт): ").strip()
        if not key:
            parser.error("Пустой API-ключ.")
    return dict(os.environ, GEMINI_API_KEY=key)


def show_status():
    from scripts.check_submission import check
    from scripts.score import load_records

    files = [
        ("Входы", "data/submission/inputs.jsonl", 18),
        ("Ручная разметка", "data/submission/manual.jsonl", 18),
        ("Встречные проверки", "data/submission/reviews.jsonl", 18),
        ("Согласованный эталон", "data/submission/final_annotations.jsonl", 18),
        ("Baseline", "data/submission/llm_raw.jsonl", 18),
        ("Агент", "data/submission/agent_raw.jsonl", 18),
        ("Baseline: проверка человеком", "data/submission/llm_corrected.jsonl", 18),
        ("Агент: проверка человеком", "data/submission/agent_corrected.jsonl", 18),
        ("Устойчивость: оригиналы", "data/robustness/original_predictions.jsonl", 8),
        ("Устойчивость: варианты", "data/robustness/predictions.jsonl", 16),
    ]
    for label, path, expected in files:
        try:
            count = len(load_records(path)) if Path(path).exists() else 0
            print(f"{label}: {count}/{expected}")
        except (ValueError, KeyError) as error:
            print(f"{label}: ошибка формата ({error})")
    result = check()
    print("\nКомплектность: " + ("ГОТОВО" if result["ok"] else "НЕ ЗАВЕРШЕНА"))
    print("Подробности: python scripts/check_submission.py")
    print("Самостоятельность разметки и понимание кода требуют человеческого подтверждения.")
    return 0


def main(argv=None):
    parser, lock = parser_for_cli()
    args = parser.parse_args(argv)
    # All documented article paths are relative to the project, even when called from elsewhere.
    os.chdir(ROOT)
    if args.command == "review":
        papers = (
            [args.paper]
            if args.paper
            else {m["participant_id"]: [m["paper_id"]] for m in load_team()}.get(args.student)
        )
        if not papers:
            parser.error("Для другого ID участника укажите --paper")
        for paper in papers:
            for method in ("llm_corrected", "agent_corrected"):
                suggestions = Path("data/source_reviews") / (method + ".jsonl")
                if not suggestions.exists():
                    parser.error(f"Не найден файл предложений {suggestions}")
                result = subprocess.run(
                    [
                        sys.executable,
                        "scripts/annotate_human.py",
                        "--method",
                        method,
                        "--student",
                        args.student,
                        "--paper",
                        paper,
                        "--suggestions",
                        str(suggestions),
                    ],
                    check=False,
                )
                if result.returncode:
                    return result.returncode
        return 0
    if args.command == "status":
        return show_status()
    if args.command == "report":
        return subprocess.run([sys.executable, "scripts/build_report.py"], check=False).returncode
    if args.command == "check":
        for command in [
            ["scripts/check_frozen.py"],
            ["-m", "unittest", "discover", "-s", "tests", "-v"],
            ["scripts/validate.py"],
        ]:
            result = subprocess.run([sys.executable, *command], check=False)
            if result.returncode:
                return result.returncode
        print(
            "Код и имеющиеся данные проверены. Отсутствующие результаты смотрите в cli.py status."
        )
        return 0
    if args.command in ("all", "robustness", "check-api"):
        env = configure_key(args, parser)
        command = [sys.executable, "scripts/run_experiments.py"]
        if args.command == "check-api":
            command.append("--preflight")
        elif args.command == "robustness":
            command.extend(["--only", "robustness"])
        return subprocess.run(command, env=env, check=False).returncode

    if args.top_k < 1 or args.max_chars < 1 or args.interval < 0 or args.retries < 0:
        parser.error(
            "top-k/max-chars должны быть положительными, interval/retries — неотрицательными."
        )
    changed = (
        args.model != lock["model"]
        or args.base_url.rstrip("/") != lock["base_url"].rstrip("/")
        or args.top_k != lock["top_k"]
        or args.max_chars != lock["max_chars"]
    )
    if changed and args.output is None:
        parser.error(
            "Для других модели/параметров задайте отдельный --output; финальные эксперименты не смешиваются."
        )
    output = args.output or Path("data/submission") / (
        "agent_raw.jsonl" if args.command == "agent" else "llm_raw.jsonl"
    )
    protected = {
        ROOT / "data/submission/agent_raw.jsonl",
        ROOT / "data/submission/llm_raw.jsonl",
        ROOT / "data/robustness/original_predictions.jsonl",
        ROOT / "data/robustness/predictions.jsonl",
    }
    if (
        changed or args.input.resolve() != (ROOT / "data/submission/inputs.jsonl").resolve()
    ) and output.resolve() in protected:
        parser.error(
            "Для изменённой конфигурации/набора входов нужен отдельный файл вне основных результатов."
        )
    if subprocess.run([sys.executable, "scripts/check_frozen.py"], check=False).returncode:
        return 1
    from scripts.provenance import completed_run

    settings = dict(
        method=args.command,
        model=args.model,
        base_url=args.base_url,
        top_k=args.top_k,
        max_chars=args.max_chars,
    )
    if completed_run(output, args.input, settings):
        print(f"Сохранённый запуск полностью проверен: {output}. API не вызывается.")
        return 0
    env = configure_key(args, parser)
    command = [
        sys.executable,
        "run.py",
        "--method",
        args.command,
        "--input",
        str(args.input),
        "--output",
        str(output),
        "--model",
        args.model,
        "--base-url",
        args.base_url,
        "--top-k",
        str(args.top_k),
        "--max-chars",
        str(args.max_chars),
        "--interval",
        str(args.interval),
        "--retries",
        str(args.retries),
        "--logs",
        str(args.logs),
        "--resume",
    ]
    print(f"Режим: {args.command}; модель: {args.model}", flush=True)
    print(
        f"Google GenAI SDK: Interactions API; JSON; контекст блоков до {args.max_chars} символов.",
        flush=True,
    )
    print(f"Ответы: {output}; логи: {args.logs / output.stem}", flush=True)
    print("Продолжение включено. После прерывания повторите эту же команду.", flush=True)
    return subprocess.run(command, env=env, check=False).returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print(
            "\nЗапуск прерван. Уже записанные ответы сохранены; повторите команду для продолжения.",
            file=sys.stderr,
        )
        sys.exit(130)
