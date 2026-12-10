"""Run the baseline or agent with immutable outputs and resumable JSONL records."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.error import URLError

from scripts.runtime_config import load_settings
from src.agent import run_agent
from src.baseline import run_baseline
from src.llm import GOOGLE_BASE_URL, LLM
from src.paper_loader import load_paper, read_inputs
from src.validation import validate_prediction


def main():
    defaults = load_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["baseline", "agent"], required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=defaults["model"])
    parser.add_argument("--base-url", default=defaults["base_url"])
    parser.add_argument("--top-k", type=int, default=defaults["top_k"])
    parser.add_argument("--max-chars", type=int, default=defaults["max_chars"])
    parser.add_argument("--logs", default="logs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--interval", type=float, default=4)
    args = parser.parse_args()
    if not args.model or args.base_url.rstrip("/") != GOOGLE_BASE_URL:
        parser.error("Укажите модель Google и endpoint Google GenAI Interactions API")
    if args.top_k < 1 or args.max_chars < 1:
        parser.error("Бюджет контекста и top-k должны быть положительными")
    if args.retries < 0 or args.interval < 0:
        parser.error("Число повторов и пауза должны быть неотрицательными")
    rows = read_inputs(args.input)
    if not rows:
        raise ValueError("Файл входов пуст")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.logs) / output.stem
    log_dir.mkdir(parents=True, exist_ok=True)
    runner = run_agent if args.method == "agent" else run_baseline
    llm = LLM(args.model, args.base_url, retries=args.retries, interval=args.interval)
    settings = {
        "method": args.method,
        "model": args.model,
        "base_url": args.base_url,
        "top_k": args.top_k,
        "max_chars": args.max_chars,
        "input_sha256": file_hash(Path(args.input)),
        "articles": {row["article_path"]: file_hash(Path(row["article_path"])) for row in rows},
        "code": {
            str(p): file_hash(p)
            for p in [Path("run.py"), *sorted(Path("src").glob("*.py"))]
            if p.name != "local_settings.py"
        },
    }
    completed = resume_ids(output, rows, settings) if args.resume and output.exists() else set()
    if output.exists() and not args.resume:
        raise ValueError("Файл вывода уже существует. Для продолжения укажи --resume.")
    if not output.exists():
        manifest = output.with_suffix(".run.json")
        with manifest.open("x", encoding="utf-8") as target:
            json.dump(settings, target, ensure_ascii=False, indent=2)
    mode = "a" if args.resume and output.exists() else "x"
    with output.open(mode, encoding="utf-8") as target:
        for index, row in enumerate(rows, 1):
            if row["instance_id"] in completed:
                print(f"Пропуск готового ответа: {row['instance_id']}", flush=True)
                continue
            print(f"{args.method}: {index}/{len(rows)} — {row['instance_id']}", flush=True)
            trace = {
                "instance_id": row["instance_id"],
                "method": args.method,
                "model": args.model,
                "base_url": args.base_url,
                "top_k": args.top_k,
                "max_chars": args.max_chars,
            }
            start = llm.calls
            history_start = len(llm.history)
            try:
                paper = load_paper(row)
                trace["paper"] = paper
                result = runner(row, paper, llm, args.top_k, args.max_chars, trace)
                target.write(json.dumps(result, ensure_ascii=False) + "\n")
                target.flush()
            except Exception as error:
                trace["error"] = str(error)
                raise
            finally:
                trace["llm_calls"] = llm.calls - start
                trace["requests"] = llm.history[history_start:]
                path = log_dir / f"{index:04d}.json"
                attempt = 2
                while path.exists():
                    path = log_dir / f"{index:04d}_attempt{attempt:02d}.json"
                    attempt += 1
                with path.open("x", encoding="utf-8") as log:
                    json.dump(trace, log, ensure_ascii=False, indent=2)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resume_ids(output, rows, settings):
    manifest = output.with_suffix(".run.json")
    if not manifest.exists():
        raise ValueError(
            "У старого запуска нет файла настроек .run.json. Выбери новый файл вывода."
        )
    if json.loads(manifest.read_text(encoding="utf-8")) != settings:
        raise ValueError(
            "Настройки, код или данные изменились. Для этого запуска нужен новый файл вывода."
        )
    by_id = {row["instance_id"]: row for row in rows}
    completed = set()
    content = output.read_text(encoding="utf-8")
    if content and not content.endswith("\n"):
        raise ValueError("Последняя строка вывода оборвана. Сначала проверь файл вручную.")
    for line in content.splitlines():
        result = json.loads(line)
        iid = result.get("instance_id")
        if iid not in by_id or iid in completed:
            raise ValueError("Неизвестный или повторяющийся instance_id в файле вывода")
        paper = load_paper(by_id[iid])
        validate_prediction(result, iid, [block["bid"] for block in paper["blocks"]])
        completed.add(iid)
    return completed


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, URLError) as error:
        print(f"Запуск остановлен: {error}", file=sys.stderr)
        sys.exit(1)
