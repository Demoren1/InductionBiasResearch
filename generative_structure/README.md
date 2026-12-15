# Генерация масок и индексаторов

[**NF-VAE по экспериментам**](NF_VAE.md) · [**Итоговый отчёт за 3 ноября**](reports/FINAL_REPORT_2026-11-03.md) · [**Сравнение NF-VAE и MADE**](reports/studies/SINE_AR_REPAIR_2026-11-03.md) · [Графики по экспериментам](reports/assets/README.md)

С сентября 2026 года исследовался перенос структуры сети между задачами. В ранних
опытах генератор предлагал **маску** — какие связи оставить. Позже он стал
предсказывать **индексатор**. Ноль отключает связь, одинаковые положительные
индексы задают общий обучаемый вес. На новой задаче структура фиксируется,
а численные значения весов в кодбуке обучаются заново.

![Схема переноса индексатора на новую задачу](reports/assets/2026-11-03/method.svg)

## Как менялся генератор

| Этап | Что смотреть в коде | Отчёт и графики |
|---|---|---|
| Сентябрь · согласие декодеров VAE | [Поиск маски по нескольким задачам](september/pattern/evaluation/run_multi_pattern_agreement.py) | [19 сентября](reports/FINAL_REPORT_2026-09-19.md) · [Маски](reports/assets/2026-09-19/cross_pattern_agreement_masks.png) |
| Сентябрь · генерация матрицы U и групп весов | [Ранние реализации и команды](september/README.md) | [Сводка по U](reports/GENERATOR_U_SUMMARY_2026-09-25.md) · [27 сентября](reports/FINAL_REPORT_2026-09-27.md) |
| Кооперативный поиск маски | [Генератор и оценщик на Transformer](generator_evaluator/models/transformer.py) · [Критерии отбора](generator_evaluator/search/quality.py) | [Алгоритм](reports/best_algo.md) · [Ранняя статья](reports/earlier_manuscript/main.pdf) |
| 13 октября · NF-VAE для Pattern и нескольких масок | [Pattern](pattern/README.md) · [Multimask](multimask/README.md) | [Протокол и перенос](reports/FINAL_REPORT_2026-10-13.md) · [Маски](reports/assets/2026-10-13/pattern_masks.png) |
| 20 октября · пересекающиеся группы | [MaskVAE и поиск по z](overlapping_groups/README.md) | [Отчёт](reports/FINAL_REPORT_2026-10-20.md) · [Качество декодера](reports/overlapping_groups/VAE_QUALITY_2026-10-20.md) |
| 25–26 октября · композиция частей маски | [Синусоиды и partwise NF-VAE](sine_mask_vae/README.md) | [VAE Solver](reports/vae_solver/README.md) · [Сводка](reports/FINAL_REPORT_2026-10-26.md) · [Графики](reports/assets/2026-10-26/) |
| 28 октября · генерация групп весов | [IndexVAE](pattern/codebook/models.py) · [Запуск](pattern/codebook/run.py) | [Кодбук Pattern](reports/pilots/PATTERN_CODEBOOK_2026-10-28.md) · [Индексаторы](reports/assets/2026-10-28/pattern_codebook/indexators.png) |
| 28 октября · NF-VAE со скрытой структурой | [Синтетика](experiments/structure_search_v2/README.md) · [Изображения](experiments/structure_search_v2/IMAGES.md) · [Контроль](experiments/structure_only_v1/README.md) | [Перенос](reports/pilots/STRUCTURE_TRANSFER_2026-10-28.md) · [Матрицы и маски](reports/pilots/STRUCTURE_TRANSFER_INDEXATORS_2026-10-28.md) |
| 1 ноября · авторегрессия по 88 позициям | [IndexMADE](pattern/autoregressive/model.py) · [Протоколы и команды](pattern/autoregressive/README.md) | [Сравнение](reports/pilots/PATTERN_AUTOREGRESSIVE_2026-11-01.md) · [Анализ ошибок](reports/pilots/PATTERN_AUTOREGRESSIVE_DEBUG_2026-11-01.md) · [Индексаторы](reports/assets/2026-11-01/autoregressive_20261101_v2/indexators.png) |
| 3 ноября · перенос на новые сочетания | [Исходный AR](experiments/sine_ar_current_v1/README.md) · [Сравнение на общем банке](experiments/sine_ar_repair_v1/README.md) | [Диагностика](reports/studies/SINE_AR_FILTER_DIAGNOSIS_2026-11-03.md) · [Результаты](reports/studies/SINE_AR_REPAIR_2026-11-03.md) · [График](reports/assets/2026-11-03/sine_ar_repair/comparison.svg) |

Ранние отчёты описывают [первые опыты с CVAE 8 сентября](reports/FINAL_REPORT_2026-09-08.md),
[проверку согласия 13 сентября](reports/FINAL_REPORT_2026-09-13.md) и
[генерацию групп весов 15 сентября](reports/FINAL_REPORT_2026-09-15.md).
История обучения Transformer описана в [отчёте о совместном поиске](reports/best_algo.md). В подборку вошли только модули модели и отбора предложений.

## Что удалось перенести

**Синусоиды.** На четырёх новых сочетаниях частей маски partwise NF-VAE дал
86,20% успешных поисков, MADE с зашумлением другого выхода и настройкой
решателя — 85,16% (327 из 384). В этом опыте заранее известно, какие связи
принадлежат каждому из двух выходов. [Таблица сравнения](reports/assets/2026-11-03/sine_ar_repair/comparison.csv).

![Сравнение генераторов масок на одном банке](reports/assets/2026-11-03/sine_ar_repair/comparison.png)

**Dynamic Signal.** На пяти независимых банках связывание весов дало в среднем
4,61 п. п. по сравнению с той же маской без связывания. Простые частотные
предложения дали близкий к AR результат. [Код](experiments/dynamic_signal_v1/README.md) ·
[Отчёт](reports/studies/DYNAMIC_SIGNAL_FIVE_BANKS_2026-11-01.md) ·
[Сравнение](reports/assets/dynamic_signal_v1/bank_repeats/comparison.png).

**Новые функции tanh.** При 128 обучающих примерах генератор решил 15 из 16
задач, перенос целого индексатора из банка — 16 из 16. При 2048 примерах
с задачей справился и плотный Adam. [Код](experiments/generative_structure_transfer_v1/README.md) ·
[Теория](theory/GENERATIVE_STRUCTURE_TRANSFER_THEORY_2026-11-02.md) ·
[Отчёт](reports/studies/GENERATIVE_STRUCTURE_TRANSFER_PILOT_2026-11-02.md) ·
[График](reports/assets/2026-11-02/generative_structure_transfer/comparison.png).

## Контрольные эксперименты

- **MNIST и Fashion-MNIST.** [Перенос масок пикселей](experiments/real_image_ar/README.md), [отчёт](reports/studies/REAL_IMAGE_AUTOREGRESSIVE_2026-11-02.md) и [сравнение с плотными моделями](reports/assets/real_image_ar/v1/primary_comparison.png).
- **Плохие локальные минимумы.** [Перенос структуры](experiments/basin_structure_transfer_v1/README.md), [маршрутизация](experiments/basin_routing_v1/README.md), [снятие ограничений](experiments/basin_release_v1/README.md) и [разбор результатов](reports/studies/BASIN_RELEASE_CONTROL_2026-11-03.md).
- **Поиск без извлечения структуры из весов.** [Код](experiments/random_structure_search_v1/README.md), [отчёт](reports/RANDOM_STRUCTURE_SEARCH_2026-11-03.md) и [найденные маски](reports/assets/2026-11-03/random_structure_search/obtained_masks.svg).

## Как работать с подборкой

Отчёты и рисунки открываются без установки зависимостей. Из корня репозитория
можно вывести сохранённую сводку без запуска обучения.

```bash
cd generative_structure
python3 -m sine_mask_vae status
```

Для новых запусков используйте отдельное окружение Python и
`python3 -m pip install -r requirements.txt`. Команды для конкретных серий
приведены в их README. Рабочий каталог — `generative_structure/`.
Для [сентябрьского кода](september/README.md) нужно перейти в `september/`,
где лежит ранняя версия пакета `pattern`. Для большинства полных прогонов
нужен GPU. Номера устройств в старых командах соответствуют исходной машине.

Здесь собраны код, конфигурации, отчёты, рисунки и компактные таблицы.
Банки решений, веса, сырые датасеты и полные траектории обучения исключены.
Часть этапов требует сначала собрать банк или обучить модель. Некоторые
скрипты построения графиков читают полные результаты и могут перезаписать
готовые рисунки, поэтому запускайте их в отдельной копии.

## Происхождение

Сентябрьские реализации взяты из `03c213b2` и `5d74d530`, части Transformer —
из `b3c43213`. Для октября и ноября использованы снимки `022b6ca4`,
`fcfa8368` и `ba738491`. При сборке обновлены импорты, относительные пути
и ссылки. Датированные отчёты сохраняют исходные результаты. Пути и хеши
в описаниях запусков могут относиться к материалам, доступным только в Git
или в первоначальной рабочей директории.

Дальнейшие исследования восстановления групп SRR/aSRR описаны в
[основном проекте](../README.md).
