# Проверка научных утверждений по полному тексту статьи

Проект по [условию](project.md): ручная разметка, однопроходная LLM и многошаговый агент. В команде три участника: student_01 — P08, student_02 — P24, student_03 — P12; по шесть claims на человека. Используется только **Google GenAI Interactions API**, модель `gemini-3.5-flash-lite`.

Сохранены 18 ответов baseline, 18 ответов агента, 8 оригинальных и 16 преобразованных входов устойчивости с ответами. Baseline совпал с согласованными метками в 14/18 случаях, агент — в 16/18. Оба файла человеческих исправлений заполнены и проходят строгую валидацию. Время проверки подтверждено участниками как фактическое; хронология самостоятельной первичной разметки и последующей помощи ИИ не определяется автоматически по файлам. Полная сверка требований и необходимых действий — [reports/project_audit.md](reports/project_audit.md), исследовательский отчёт — [reports/report.md](reports/report.md).

## Установка

Python 3.10+ в окружении с pip:

```bash
python3 -m pip install -r requirements.txt
```

Задайте `GEMINI_API_KEY` или `GOOGLE_API_KEY` в окружении либо в локальном `.env` (образец — `.env.example`). Значения читаются буквально, без выполнения Python или shell. `.env` исключён из Git; не включайте его в сдаваемый архив.

## Структура шаблона

```text
run.py                    # стандартный запуск baseline/agent
src/                      # чтение статьи, retrieval, verification, self-check, Google API
schemas/                  # JSON-схемы и проверки ссылок на bid
scripts/                  # валидация, метрики, подготовка PDF и аудит
data/
  papers/                 # полные статьи с устойчивыми bid
  examples/               # синтетические примеры исходного шаблона
  submission/             # claims, библиография, разметка и сырые ответы
  robustness/             # 8 оригиналов, 16 вариантов, manifest и ответы
logs/                     # исходные запросы, ответы и промежуточные шаги
outputs/                  # новые запуски; experiment_code/ — код сохранённого эксперимента
reports/                  # отчёт, вклад участников, аудит и метрики
tests/                    # проверки кода и данных без сетевых вызовов
```

Иерархия сохраняет все обязательные каталоги и модули шаблона. `cli.py`, дополнительные модули и схемы расширяют её. Проверенные участниками `llm_corrected.jsonl` и `agent_corrected.jsonl` находятся в `data/submission/`. Скачанный шаблон вынесен в `../project-repo-main-reference/` для сравнения. В его девяти Python-файлах реализации отсутствуют; синтетические примеры перенесены в `data/examples/`.

## Проверки и отчёт без API

Выполняйте из корня проекта:

```bash
python3 cli.py status
python3 cli.py check
python3 cli.py report
python3 scripts/validate.py --kind paper --pathdata/papers/SYNTH_P01.json
python3 scripts/validate.py --kind input --pathdata/submission/inputs.jsonl
python3 scripts/validate.py --kind prediction --pathdata/submission/agent_raw.jsonl --inputsdata/submission/inputs.jsonl
python3 scripts/validate.py --strict
python3 scripts/check_submission.py --data-dirdata/submission
```

Обе строгие проверки завершаются с кодом 0. `cli.py check` проверяет код и существующие данные; это отдельная проверка от готовности сдачи.

Дополнительная проверка полноты PDF:

```bash
python3 -m pip install -r requirements-prep.txt
python3 scripts/audit_project.py --pdf --template ../project-repo-main-reference
python3 scripts/prepare_papers.py --out outputs/prepared_papers
```

Подготовка пишет новые копии и не меняет входы, разметку или статьи эксперимента. Для P12 исходный extractor — PyMuPDF 1.26.6, для P08/P24 — 1.26.7. На 1.26.7 блоки всех трёх статей воспроизводятся; у P12 отличаются только метаданные версии extractor. Проверка всех PDF включена в тесты при установленном `requirements-prep.txt`.

## Запуск

Стандартный интерфейс из условия работает с настройками Google из `reports/current_experiment.json`:

```bash
python3 run.py --method baseline --inputdata/submission/inputs.jsonl --output outputs/llm_raw.jsonl
python3 run.py --method agent --inputdata/submission/inputs.jsonl --output outputs/agent_raw.jsonl
```

Эти команды запускают **текущую версию кода** и расходуют API-квоту. Уже существующий output защищён от перезаписи; `--resume` продолжает только запуск с теми же кодом, данными и настройками. Промпты и параметры сохраняются в логах, хеши — в соседнем `.run.json`.

```bash
python3 cli.py baseline
python3 cli.py agent
python3 cli.py robustness
```

Эти команды проверяют готовые серии и завершаются без API-вызовов, если все ответы уже сохранены. Для новой серии текущего кода укажите отдельный `--output`. Для точного запуска версии, которой получены опубликованные результаты:

```bash
python3 scripts/reproduce_experiment.py --output outputs/reproduced_agent.jsonl
```

Последняя команда использует `outputs/experiment_code/`, вызывает Google и сохраняет ответы отдельно. Стохастичность сервиса допускает отличия ответов даже при temperature=0. Старые manifest, результаты и логи при рефакторинге не менялись; их исходная версия проверяется `scripts/check_frozen.py`.

## Человеческая проверка

```bash
python3 cli.py review --student student_01
python3 cli.py review --student student_02
python3 cli.py review --student student_03
```

Сверка всех 36 ответов с точными цитатами подготовлена при помощи Codex и проверена участниками команды. Проверенные файлы находятся в `data/submission/`; идентичные копии с цитатами — в `data/source_reviews/`. Проверка её ссылок и расчёт числа изменений: `python3 scripts/check_source_reviews.py`. CLI использует назначение статей из `data/submission/team.json`; интерактивный режим сохраняет отдельно фактическую работу человека и измеряет время.

Файлы заявленной ручной разметки, встречных проверок и итоговых меток сохранены без изменений. Их методологические ограничения изложены в отчёте; автоматическая валидация не подтверждает самостоятельность участников.
