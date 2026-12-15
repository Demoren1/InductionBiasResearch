# Результаты

| Проверка | Компактные данные |
|---|---|
| Основные таблицы статьи | [Результаты, включая Aug-miniImageNet](paper_transfer_2026-11-21/summary.json), [время получения базисов](paper_transfer_2026-11-21/basis_times.json), [описание алгоритма и протокол](../paper/theory/ASRR_UNIVERSAL_2026-11-21.md) |
| CNN с фиксированным базисом и обучаемой метрикой | [Подбор поворота на Aug-Omniglot](omniglot_matched_conv4_2026-12-03/rotation_scale_2026-12-06/summary.json), [Aug-miniImageNet](omniglot_matched_conv4_2026-12-03/mini_rotation_scale_2026-12-06/summary.json), [архивный тест рангов](omniglot_matched_conv4_2026-12-03/asrr_rank_followup/test_summary.json) |
| Поворот aSRR на WISDM | [Протокол](mlp_scaled_rotation_2026-12-06/wisdm/protocol.json), [результаты](mlp_scaled_rotation_2026-12-06/wisdm/results.json) |
| Дополнительные сравнения на синтетике, Omniglot и UCI HAR | [Протокол и итоги](compact_experiments_2026-11-18/REPORT.md) |
| Omniglot, 64 нейрона | [Общее сравнение](omniglot64_2026-11-18/results_with_lutq.json), [кластеризация aSRR](omniglot64_2026-11-18/clustering_results.json) |
| FC100 и NinaPro | [Подбор и парные сравнения](fc100_ninapro_2026-11-18/tuning/REPORT.md) |
| Компенсированные слияния aSRR | [FC100](asrr_compensated_merging_2026-11-19/fc100/target_results.json), [синтетика](asrr_compensated_merging_2026-11-19/synthetic.json), [Omniglot](asrr_compensated_merging_2026-11-19/target_results.json) |
| Дополнительные опыты | [Каталог отчётов](../paper/theory/README.md): совместимость групп, общий старт, сдвиг задач, градиентные предложения и сокращение бюджета |
| Предыдущее сравнение | [Benchmark 7 ноября](benchmark_2026-11-07/README.md) |

Архивы `scoring.npz` дополнительных сравнений содержат ответы и ровно те
предсказания, по которым считались метрики. `scoring_lineage.json`
сохраняет их контрольные суммы и происхождение. Архивы
`selected_indexators.npz` содержат выбранные дискретные группы;
полные непрерывные базисы и промежуточные состояния не публикуются.
Метрики этих сравнений можно пересчитать из корня репозитория.

```bash
python -m experiments.paper_compact_v1.evidence
```

Новые файлы под `artifacts/` по умолчанию игнорируются Git.
Итоговые отчёты, небольшие сводки, предсказания и выбранные структуры
публикуются отдельным, явно выбранным набором файлов. Датасеты,
чекпойнты и каталоги выполнения хранятся локально.
В журналах за [20 ноября](../archive/2026-11-20/README.md) и
[15 декабря](../archive/2026-12-15/README.md) перечислены удалённые
материалы и данные, которые потребуется подготовить заново. Пути в старых регистрациях относятся
к первоначальным прогонам и могут больше не существовать.
