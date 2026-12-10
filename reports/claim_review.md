# Сверка claims и ответов по источникам

Сверка 18 утверждений и 36 ответов с исходными статьями подготовлена участниками команды. Точные цитаты, страницы, доказательства и изменения относительно сырых ответов сохранены в `data/source_reviews/`. 

| Claim | Предварительный вывод | Baseline | Агент | Страницы PDF |
|---|---|---|---|---|
| P08_01 | warranted | warranted | warranted | 8 |
| P08_02 | warranted | overclaimed | warranted | 3, 8 |
| P08_03 | contradicted | warranted | warranted | 8 |
| P08_04 | warranted | warranted | warranted | 8, 9 |
| P08_05 | contradicted | warranted | warranted | 8, 9 |
| P08_06 | warranted | warranted | warranted | 7, 8, 9 |
| P24_01 | warranted | warranted | warranted | 4 |
| P24_02 | warranted | insufficient | warranted | 4 |
| P24_03 | warranted | warranted | warranted | 4 |
| P24_04 | warranted | warranted | warranted | 5 |
| P24_05 | warranted | warranted | warranted | 5 |
| P24_06 | warranted | warranted | warranted | 6, 18 |
| P12_01 | warranted | warranted | warranted | 5, 7 |
| P12_02 | warranted | warranted | warranted | 6, 7 |
| P12_03 | warranted | warranted | warranted | 6, 7 |
| P12_04 | warranted | warranted | warranted | 6, 7 |
| P12_05 | warranted | warranted | warranted | 7, 8 |
| P12_06 | warranted | warranted | warranted | 11, 12 |

## P08_01: warranted

Table 2, PDF p. 8: максимум F1 среди всех 17 оценённых моделей равен 64.2 у Kimi k1.5; GPT-4o=64.0, Gemini-2.0-Flash=63.8, остальные ниже. Это максимум опубликованных значений, а не доказанное статистически значимое превосходство.

Evidence: b0430, b0431, b0432, b0433, b0434, b0435, b0436, b0437, b0438, b0439, b0440, b0441, b0442, b0443, b0444, b0445, b0446.

## P08_02: warranted

Table 2, p. 8: F1 QVQ-72B=62.0 и Qwen2-VL-72B=56.2; 62.0−56.2=5.8 пункта. Относительный прирост около 10.3%. Введение p. 3 сообщает 6.8%, что конфликтует с таблицей; это не отменяет конкретное табличное сравнение.

Evidence: b0442, b0440, b0427, b0153.

## P08_03: contradicted

Table 2, p. 8: у InternVL2.5-8B Relevance Rate=96.8, а 98.4 относится к Efficiency Avg. У InternVL2.5-78B-MPO Relevance Rate=99.2 и Efficiency Avg=99.6. Поэтому заявленные метрика, число и максимум расходятся с таблицей; повтор утверждения в b0425 не устраняет противоречие.

Evidence: b0425, b0436, b0439.

## P08_04: warranted

Table 2, p. 8 публикует Stability=−6.8 для InternVL2.5-8B, что соответствует claim. При этом напечатанные perception accuracy 56.8−63.8 дают −7.0. Это внутреннее расхождение источника; claim касается опубликованного Stability, а не самостоятельно вычисленной разности.

Evidence: b0436, b0469.

## P08_05: contradicted

Текст p. 9 сообщает −4.8 и +2.4, но Table 2 p. 8 даёт Qwen2-VL-7B: 25.8−30.4=−4.6; Qwen2-VL-72B: 38.9−36.6=+2.3. Направления совпадают, точные числа противоречат таблице. Причина расхождения в статье не установлена.

Evidence: b0470, b0437, b0440.

## P08_06: warranted

Table 2, p. 8: Reflection Quality Virgo=60.6%, QVQ=61.7%; дополнения до 100% равны 39.4% и 38.3%, то есть примерно 40%. Текст p. 9 подтверждает пересказ. По определению p. 7 измеряется валидность/полезность шагов, а не причинный эффект каждого шага на итоговую accuracy.

Evidence: b0471, b0441, b0442, b0385.

## P24_01: warranted

Table 2, p. 4, Qwen2.5-7B-Instruct, столбец WebShop hard: base=17.4, train Ueasy=77.5; 77.5−17.4=60.1 пункта. Размер модели, режим обучения и тестовый split совпадают с claim.

Evidence: b0093, b0094, b0072.

## P24_02: warranted

Table 2, p. 4, Qwen2.5-3B-Instruct, один столбец AlfWorld all: train Uhard=93.8, train Ueasy=85.1; 93.8−85.1=8.7 пункта. Сравниваются строки обучения, а не easy/hard тестовые столбцы.

Evidence: b0088, b0089, b0072, b0073.

## P24_03: warranted

Table 2, p. 4, 3B, BabyAI all: curriculum Ueasy+Uhard=89.3, easy-only=87.3, hard-only=86.0; 89.3−87.3=2.0 и 89.3−86.0=3.3 пункта. Все условия claim соблюдены.

Evidence: b0088, b0089, b0091, b0074.

## P24_04: warranted

Table 3, p. 5: для каждой обучающей среды усреднены изменения по четырём остальным средам, затем по пяти строкам обучения. По напечатанным значениям получаются 3.3235 для 3B и 3.4405 для 7B, то есть 3.32 и 3.44. Средние уже округлённых Delta Held-Out дают 3.326 и 3.442; различие возникает на этапе округления промежуточных значений.

Evidence: b0109, b0113, b0114, b0115, b0116, b0117, b0118, b0119, b0120, b0121, b0122, b0123, b0124.

## P24_05: warranted

Table 3, p. 5, 7B после обучения BabyAI: WebShop 28.59→10.25 (−18.34). Изменения на четырёх held-out средах −18.34, −1.78, +5.62, +1.57 дают среднее −3.2325, то есть −3.23. Средний held-out gain не равен отдельному падению WebShop.

Evidence: b0119, b0124, b0111.

## P24_06: warranted

Table 11, p. 18: отдельное обучение TextCraft даёт 80.88, последовательность WebShop→TextCraft — 82.50 (+1.62). WebShop после отдельного обучения 86.50, после последовательности 86.32 (−0.18). 80.88 — single-task baseline TextCraft, а не результат TextCraft у модели, обученной только WebShop.

Evidence: b0999, b1001, b1009, b0132.

## P12_01: warranted

Table 1, p. 7: максимум Original MATH500 среди семи оценённых моделей равен 93.5% у claude-haiku-4-5-20251001-thinking, следующий результат 93.1%. Разница 0.4 пункта; статистическая значимость не установлена.

Evidence: b0196, b0197, b0198, b0199, b0200, b0201, b0202, b0094.

## P12_02: warranted

Table 1, p. 7: thinking vs non-thinking Claude Haiku: KD-Near 85.9>80.6 (+5.3), KD-Far 81.6>79.0 (+2.6), MC-Near 91.8>88.2 (+3.6), MC-Far 89.5>85.3 (+4.2). Все четыре сравнения подтверждены.

Evidence: b0197, b0199, b0096.

## P12_03: warranted

Table 2, p. 7: SFT Original=100.0%; MC-Far 43.4<68.6 у Base (−25.2 пункта), KD-Near 47.1<64.4 (−17.3). Утверждение не распространяется на другие модели или условия.

Evidence: b0203, b0204, b0112.

## P12_04: warranted

Table 2, p. 7: GSPO vs Base: Original 85.3>77.5 (+7.8), KD-Near 74.2>64.4 (+9.8). Оба конкретных сравнения подтверждены.

Evidence: b0203, b0205, b0112.

## P12_05: warranted

Table 3, p. 8: GPQA, gemini-3-pro-all: Original=91.3%, MC-Far=70.0%; 91.3−70.0=21.3 процентного пункта. Это абсолютное изменение, не относительное падение 21.3%.

Evidence: b0206, b0131, b0132.

## P12_06: warranted

Appendix A.4 p. 11 и Table 7 p. 12: answer accuracy MATH500=100,100,96,98%; GPQA=100% во всех четырёх условиях. Leakage=0% во всех восьми строках. Это результаты описанной человеческой оценки, а не гарантия отсутствия утечки в любых данных.

Evidence: b0185, b0225, b0226, b0227, b0228, b0229, b0230, b0231, b0232.

