# Проверка научных утверждений по полному тексту статьи


## 1. Состояние и данные

Комплект файлов прошёл проверку; новые метрики приведены ниже.

| Статья | Страницы | Блоки | Claims | Назначение |
|---|---:|---:|---:|---|
| P08 — MME-CoT: Benchmarking Chain-of-Thought in Large Multimodal Models for Reasoning Quality, Robustness, and Efficiency | 38 | 1384 | 6 | Разработка |
| P12 — ReTRE: Benchmarking LLM Transfer Robustness with Structure-Preserving Variants | 12 | 232 | 6 | Контроль |
| P24 — Does Reinforcement Fine-Tuning Improve Generalization of LLM Agents? An Empirical Study | 23 | 1023 | 6 | Разработка |

| Участник | Статья | Claims |
|---|---|---:|
| Коваленко Алексей | P08 | 6 |
| Бердникова Валерия | P24 | 6 |
| Шубина Мария | P12 | 6 |

Полные тексты находятся в `data/papers/`, исходные PDF включены в комплект. Все три PDF соответствуют сохранённым SHA-256. Библиография и версии — `data/submission/paper_sources.jsonl`. На статью приходится шесть реальных claims. Входы содержат исходное место формулировки, но не содержат готовых evidence или вердиктов.

PyMuPDF сохраняет извлекаемый текст всех страниц, подписи и приложения. Нормализованные строки таблиц добавлены с устойчивыми bid, исходные блоки сохранены. P08 содержит таблицы 1–7, P24 — 1–11, P12 — 1–7. Растровые рисунки не интерпретируются автоматически; это ограничение. Исходная и нормализованная строка могут иметь разные bid при одинаковом содержании.

## 2. Три метода и программа

Ручной метод: участник ищет evidence в PDF, записывает вердикт, объяснение и время. Первичные записи сохранены отдельно от окончательных решений.

Baseline: фиксированный BM25 по исходному claim, до 12 блоков, один LLM-вызов. Агент: LLM-анализ claim → BM25 с расширенным запросом и сравнительными строками таблицы → предварительное решение → отдельный self-check на контексте до 24 блоков. На claim приходится три LLM-вызова. Бюджет сериализованных блоков — 60000 символов на запрос; промпт, арифметические кандидаты и ответ в этот бюджет не входят. Temperature=0.

`src/verification.py` вычисляет разности Decimal между показанными строками одной таблицы и одного столбца. Кандидаты не являются готовыми метками; выбор соответствующих условий остаётся за моделью. Валидация проверяет формат и ссылки только на показанные блоки. Она не доказывает научную корректность ответа.

Агент получает больше контекста и делает больше вызовов, чем baseline. Поэтому возможный прирост нельзя приписывать исключительно self-check. Анализ предварительного и окончательного ответов позволяет отдельно увидеть исправления и ухудшения.

Версия кода, которой получены сохранённые ответы, находится в `outputs/experiment_code/`. Её хеши проверяются по неизменённым manifest файлов результатов и первоначальной фиксации `outputs/experiment_code/provenance/frozen_program_before_P12.json` с API-поправкой `outputs/experiment_code/provenance/runtime_client_patch.json`. Текущий код прошёл последующий рефакторинг: это отдельная версия, а не новый контрольный эксперимент. Изменения и хеши — `reports/refactor_manifest.json`. P12 заявлена как контрольная по материалам команды; хеши подтверждают сохранность файлов, но не доказывают, что участники не видели статью при разработке. Полная проверка требований и оставшиеся действия — `reports/project_audit.md`.

## 3. Разметка и согласование

Сохранены 18 первичных записей, 18 встречных проверок и 18 итоговых меток. Распределение final: {'warranted': 16, 'contradicted': 2}.

Первоначальные вердикты участников совпали в 17/18 случаях. В P12_06 первоначально выбрано insufficient: автор не нашёл оценку человеком. После подсказки и повторного чтения Appendix A.4 и Table 7 выбрано warranted: answer correctness 96–100%, leakage 0%. Другой участник подтвердил решение. Первичная запись, повторная проверка и финальная запись сохранены отдельно; история не переписана.

| Вид работы | Время, мин |
|---|---:|
| Первичная разметка | 166 |
| Встречные проверки | 226 |
| Повторная проверка P12_06 | 6 |

Время первичной разметки сообщено участниками. В дополнительных метаданных отмечены оформление и обсуждение разметки при помощи ИИ; эти записи не определяют, когда эта помощь подключалась относительно самостоятельного чтения статьи. Сверка 36 ответов с источниками подготовлена при помощи Codex, затем проверена участниками команды. Исправления и подтверждённое фактическое время сохранены в data/submission/*_corrected.jsonl. Распределение трёх статей между тремя участниками зафиксировано в team.json. Автор записей P12 — Шубина Мария (student_03).

## 4. Диагностика retrieval без LLM

Поиск выполнен по исходным claims с текущим бюджетом контекста, без LLM-расширения запроса. Согласованный final используется только для оценки найденных блоков и не передаётся в retrieval. Это диагностика поиска, а не accuracy агента.

| Поиск | Все: совпавшие/эталонные bid | Development | P12 control |
|---|---:|---:|---:|
| bm25@12 | 45/81 | 29/53 | 16/28 |
| bm25@24 | 54/81 | 34/53 | 20/28 |
| comparative@12 | 60/81 | 34/53 | 26/28 |
| comparative@24 | 62/81 | 34/53 | 28/28 |

Точный overlap чувствителен к альтернативным доказательствам и дублирующим представлениям таблиц. Несовпавший bid не обязательно означает научную ошибку.

## 5. Устойчивость

Подготовлены восемь оригиналов и шестнадцать вариантов: перефразирование claim и нейтральное изменение пробельного оформления статьи. Все подтверждения эквивалентности заполнены участниками; bid и непробельные токены форматированных статей сохранены.

Ниже — текущая диагностика поиска при top-k=12 без LLM. Совпадение выдачи не означает устойчивость вердиктов.

| Поиск | Преобразование | Совпало множество bid | Средний Jaccard |
|---|---|---:|---:|
| bm25 | claim_paraphrase | 0/8 | 0.6441 |
| bm25 | article_format | 8/8 | 1.0000 |
| comparative | claim_paraphrase | 1/8 | 0.6673 |
| comparative | article_format | 8/8 | 1.0000 |

Полный эксперимент завершён: 8 оригиналов и 16 вариантов. Результаты приведены ниже.

## 6. Итоговый запуск и воспроизводимость

Текущая модель — `gemini-3.5-flash-lite`, провайдер Google AI Studio, API `https://generativelanguage.googleapis.com`. Команды: `python cli.py agent`, `python cli.py baseline`, `python cli.py robustness` или `python cli.py all`. Полная серия — 144 LLM-вызова без повторов. Ключ берётся из GEMINI_API_KEY/GOOGLE_API_KEY, приватного игнорируемого `.env` или скрытого ввода; в исходники и экспериментальные логи не записывается. Повтор той же команды продолжает сохранённые результаты.

Исходные ответы и логи сохранены без изменений. `python cli.py report` пересчитывает метрики, а `data/source_reviews/` содержит сверку ответов с точными цитатами и страницами.

### Сверка источников

| Метод | Проверено | Вердикты изменены | Evidence изменены |
|---|---:|---:|---:|
| llm | 18 | 4 | 15 |
| agent | 18 | 2 | 12 |

Сверку с источниками, подготовленную при помощи Codex, проверили участники команды. Поле human_minutes содержит фактическое время, подтверждённое участниками; time_status=participant_reported_actual.

### Завершённая серия агента Gemini

Модель `gemini-3.5-flash-lite`: 18/18 ответов прошли проверку формата, ссылок на показанный контекст и соответствия успешным логам. Хеши входов, статей и сохранённой версии кода совпали с manifest.

| Показатель | Значение |
|---|---:|
| Совпадение вердиктов | 16/18 (88.9%) |
| Macro-F1 по присутствующим классам | 0.4706 |
| Evidence precision (точные bid) | 49/60 (81.7%) |
| Evidence recall (точные bid) | 49/81 (60.5%) |

Предсказанные классы: {'warranted': 18}. Стратегия «всегда warranted» дала бы 16/18; высокая accuracy при дисбалансе не подтверждает способность обнаруживать противоречия. Оба contradicted пропущены.

P08_03: модель смешала Relevance Rate=96.8 и Efficiency Avg=98.4, сославшись на авторский текст b0425. В self-check были и b0436, и b0439 с Relevance Rate=99.2; необходимые данные были доступны, но не использованы. Предварительный insufficient изменён на ошибочный warranted.

P08_05: модель повторила абзац b0470 (−4.8/+2.4), хотя в self-check присутствовали b0437 и b0440 с −4.6/+2.3. Ошибка содержательной проверки при наличии доказательств.

P24_04: класс совпал, но объяснение повторяет b0109 без вычисления среднего. В показанном self-check отсутствовали десять нормализованных строк Table 3; по этому ответу нельзя утверждать, что модель независимо пересчитала результат.

P24_06: модель использовала альтернативные нормализованные строки Table 11 b0999/b1001/b1009. Их значения подтверждают 86.50→86.32 и 80.88→82.50, хотя часть этих bid отсутствует в эталонном списке. Exact-ID overlap недооценивает такие допустимые альтернативы.

Self-check: до 16/18, после 16/18; исправлений неверного класса в верный — 0, ухудшений верного в неверный — 0. Вердикт изменён в 1 случае. Совпавших evidence стало 49 вместо 46.

Содержательная сверка сохранена в `data/source_reviews/`; точные цитаты сверены с блоками исходных статей. Подробный разбор — `reports/claim_review.md`.

### Сравнение новых сырых ответов

| Метод | Accuracy | Evidence precision | Evidence recall |
|---|---:|---:|---:|
| baseline | 14/18 | 33/46 | 33/81 |
| agent | 16/18 | 49/60 | 49/81 |

Агент исправил два ошибочных случая baseline: P08_02 (overclaimed → warranted; 62.0−56.2=5.8) и P24_02 (insufficient → warranted; 93.8−85.1=8.7). Оба метода пропустили P08_03 и P08_05. На контрольной P12 оба получили 6/6. Малый набор, дисбаланс классов и различные контексты ограничивают вывод о превосходстве.

| Устойчивость | Вердикт сохранился | Evidence совпали | Accuracy оригинал → вариант |
|---|---:|---:|---:|
| claim_paraphrase | 7/8 | 4/8 | 8/8 → 7/8 |
| article_format | 8/8 | 5/8 | 8/8 → 8/8 |

**Неустойчивость P08_02:** при перефразировании warranted изменён на overclaimed. Для оригинала модель использовала строки 62.0 и 56.2, для варианта сосредоточилась на конфликтующих пересказах 5.8% и 6.8%. Смысл входа сохранился, решение изменилось.

**Изменение evidence при устойчивом классе P24_06:** после форматирования warranted сохранился, но оригинальный набор b0132/b0999/b1001/b1009 сменился на b0132/b1001/b0999. Объяснение варианта менее явно указывает источник исходного TextCraft=80.88. Полнота доказательства и совпадение класса оцениваются отдельно.

Все восемь исходных cases устойчивости имеют warranted: эксперимент не измеряет устойчивость обнаружения contradicted. Один прогон не отделяет эффект преобразования от вариативности модели.

Метрики с человеческими исправлениями — `reports/final_metrics.json`.


### Исправления и время проверки

| Метод | Вердикты исправлены | Evidence исправлены | Всего минут | Минут на claim |
|---|---:|---:|---:|---:|
| baseline | 4/18 | 15/18 | 105.00 | 5.83 |
| agent | 2/18 | 12/18 | 105.00 | 5.83 |

### Три случая: claim, исходные ответы и проверяемые блоки

**P08_02.** QVQ-72B surpasses its base model Qwen2-VL-72B by 5.8 points in CoT quality F1.

Baseline: `overclaimed`. В разделе 4.2 (блок b0427) указано, что QVQ превосходит базовую модель на 5.8%, а в вводной части (блок b0153) говорится о 6.8%. Утверждение о 5.8 пунктах (процентах) подтверждено в b0427, но есть несоответствие в другом разделе.

Агент: `warranted`. В блоке b0427 указано, что QVQ превосходит Qwen2-VL-72B на 5.8%. В таблице 2 (блоки b0442 и b0440) для метрики F1 указаны значения: QVQ-72B = 62.0 и Qwen2-VL-72B = 56.2, их разность (62.0 - 56.2) составляет 5.8 пунктов.

Согласованная запись: `warranted`. Table 2, PDF p. 8: 62.0 − 56.2 = 5.8 F1 points. Section 4.2 confirms this difference; introduction p. 3 reports 6.8%, inconsistent with the table. Relative gain is about 10.3%; the claim correctly uses points.

Источник `b0440`, PDF с. 8: Table 2. Qwen2-VL-72B; F1 = 56.2; Precision = 77.3; Precision Image = 67.2; Precision Conclusion = 70.3; Recall = 44.2; Recall Image = 57.1; Recall Conclusion = 42.2; Robustness Avg = -2.0; Stability = -6.3; CoT Perception = 68.9; Direct Perception = 75.2; Efficacy = 2.3; CoT Reasoning = 38.9; Direct Reasoning = 36.6; Efficiency Avg = 96.5; Relevance Rate = 92.9; Relevance Image = 86.0; Relevance Conclusion = 98.7; Reflection Quality = 100

Источник `b0442`, PDF с. 8: Table 2. QVQ-72B; F1 = 62.0; Precision = 80.2; Precision Image = 73.9; Precision Conclusion = 77.5; Recall = 50.5; Recall Image = 60.1; Recall Conclusion = 48.9; Robustness Avg = -; Stability = -; CoT Perception = 70.0; Direct Perception = -; Efficacy = -; CoT Reasoning = 41.0; Direct Reasoning = -; Efficiency Avg = 74.0; Relevance Rate = 83.7; Relevance Image = 63.9; Relevance Conclusion = 95.1; Reflection Quality = 61.7

**P08_03.** InternVL2.5-8B obtains the maximum relevance of 98.4%.

Baseline: `warranted`. The text in block b0425 states that InternVL2.5-8B obtains the maximum relevance of 98.4%, and Table 2 (b0436) lists Efficiency Avg = 98.4 for InternVL2.5-8B.

Агент: `warranted`. Text block b0425 states 'for CoT efficiency, InternVL2.5-8B obtains the maximum relevance of 98.4%', and Table 2 (b0436) lists Efficiency Avg = 98.4 for InternVL2.5-8B.

Согласованная запись: `contradicted`. Section 4.2 reports 98.4% maximum relevance, but Table 2 p. 8 shows InternVL2.5-8B Relevance Rate = 96.8 and Efficiency Avg = 98.4. Other models exceed both values; InternVL2.5-78B-MPO has Relevance Rate = 99.2 and Efficiency Avg = 99.6.

Источник `b0436`, PDF с. 8: Table 2. InternVL2.5-8B; F1 = 41.1; Precision = 60.0; Precision Image = 52.4; Precision Conclusion = 50.8; Recall = 31.3; Recall Image = 40.4; Recall Conclusion = 30.6; Robustness Avg = -3.0; Stability = -6.8; CoT Perception = 56.8; Direct Perception = 63.8; Efficacy = 0.9; CoT Reasoning = 30.4; Direct Reasoning = 29.5; Efficiency Avg = 98.4; Relevance Rate = 96.8; Relevance Image = 93.0; Relevance Conclusion = 98.9; Reflection Quality = 100

Источник `b0439`, PDF с. 8: Table 2. InternVL2.5-78B-MPO; F1 = 52.7; Precision = 73.6; Precision Image = 68.4; Precision Conclusion = 63.0; Recall = 41.1; Recall Image = 53.6; Recall Conclusion = 39.1; Robustness Avg = 0.2; Stability = -2.0; CoT Perception = 68.3; Direct Perception = 70.3; Efficacy = 2.4; CoT Reasoning = 38.0; Direct Reasoning = 35.6; Efficiency Avg = 99.6; Relevance Rate = 99.2; Relevance Image = 98.1; Relevance Conclusion = 98.0; Reflection Quality = 100

**P24_02.** For Qwen2.5-3B-Instruct on AlfWorld, training on hard tasks outperforms training on easy tasks by 8.7 points on the full test set.

Baseline: `insufficient`. Текст упоминает, что для 3B модели в AlfWorld обучение на Uhard превосходит обучение на Ueasy на 8.7 пункта (блок b0072/b0073), но в таблице 2 (блоки b0089 и b0090/b0091) нет прямого указания на сравнение на 'full test set' с разницей именно в 8.7 пункта для этой конкретной комбинации (хотя в b0089 для AlfWorld all указано 93.8, а в b0090 — 91.8, либо сравнение идет с Ueasy, полные данные по которому для 3B отсутствуют в одном фрагменте).

Агент: `warranted`. Table 2 shows Qwen2.5-3B-Instruct on AlfWorld full test set ('all'): training with Uhard (b0089) achieves 93.8 and training with Ueasy (b0088) achieves 85.1, resulting in a difference of 8.7 points (93.8 - 85.1 = 8.7), which matches the claim.

Согласованная запись: `warranted`. Table 2, p. 4: AlfWorld all, 3B: 93.8 − 85.1 = 8.7.

Источник `b0088`, PDF с. 4: Table 2. Qwen2.5-3B-Instruct; train w/ Ueasy; WebShop easy = 90.3; WebShop hard = 75.3; WebShop all = 81.6; SearchQA easy = 82.7; SearchQA hard = 16.9; SearchQA all = 36.6; TextCraft easy = 97.6; TextCraft hard = 49.4; TextCraft all = 76.9; AlfWorld easy = 93.2; AlfWorld hard = 82.0; AlfWorld all = 85.1; BabyAI easy = 93.4; BabyAI hard = 79.0; BabyAI all = 87.3

Источник `b0089`, PDF с. 4: Table 2. Qwen2.5-3B-Instruct; train w/ Uhard; WebShop easy = 86.1; WebShop hard = 84.5; WebShop all = 85.2; SearchQA easy = 72.5; SearchQA hard = 19.4; SearchQA all = 35.3; TextCraft easy = 95.0; TextCraft hard = 42.2; TextCraft all = 72.3; AlfWorld easy = 96.1; AlfWorld hard = 92.9; AlfWorld all = 93.8; BabyAI easy = 92.3; BabyAI hard = 77.3; BabyAI all = 86.0


## 7. Выводы и ограничения

Текущая серия показала 14/18 совпадений у baseline и 16/18 у агента при существенно большем числе вызовов; self-check не улучшил число правильных вердиктов. Из этого нельзя делать общий вывод о превосходстве или бесполезности агента. Для новой версии выводы делаются только по её реальным ответам и согласованной разметке.

Ограничения: 18 claims, дисбаланс классов, небольшой контроль, альтернативные корректные evidence, неполное представление изображений, различие контекстов методов, подсказки при ручной работе и самосообщённое время. Отрицательный экспериментальный результат допустим; выдумывать отсутствующие результаты нельзя.

Распределение ответственности — `reports/contributions.md`. Неиспользуемые материалы удалены из рабочего дерева; версия кода эксперимента сохранена для воспроизводимости.
