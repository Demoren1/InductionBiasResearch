# Графики по экспериментам

[Код и отчёты](../../README.md) · [NF-VAE](../../NF_VAE.md) · [Общий отчёт](../FINAL_REPORT_2026-11-03.md)

## Генерация масок и групп весов

| Задача | Что предсказала модель | Как проверяли |
|---|---|---|
| Согласие нескольких VAE | [Маски разных шаблонов](2026-09-19/cross_pattern_agreement_masks.png) | [IoU и точность при разном числе задач](2026-09-19/iou_accuracy_by_n.png) |
| Поиск общей структуры | [Маски и веса](2026-09-27/selected_masks_and_weights.png) | [Отчёт за 27 сентября](../FINAL_REPORT_2026-09-27.md) |
| NF-VAE для Pattern | [Маски](2026-10-13/pattern_masks.png) | [Обучение](2026-10-13/pattern_training.png) · [Перенос](2026-10-13/pattern_transfer.png) |
| Multimask | [Несколько решений](2026-10-13/multimask_masks.png) | [Поиск](2026-10-13/multimask_search.png) · [Перенос](2026-10-13/multimask_transfer.png) |
| Пересекающиеся группы | [Маски VAE](../overlapping_groups/figures/vae_v1_masks.png) · [Выборка из prior](../overlapping_groups/figures/vae_v1_prior.png) | [Качество](2026-10-20/overlapping_groups/quality.png) · [Сравнение критериев](2026-10-20/overlapping_groups/fitness_comparison.png) |
| Pattern с четырьмя общими весами | [IndexVAE](2026-10-28/pattern_codebook/indexators.png) · [MADE](2026-11-01/autoregressive_20261101_v2/indexators.png) | [VAE](2026-10-28/pattern_codebook/comparison.png) · [AR](2026-11-01/autoregressive_20261101_v2/comparison.png) · [Температура](2026-11-01/autoregressive_debug/temperature.png) |
| MLP с 32 группами | [Назначения весов](2026-10-28/structure_only/mlp_indexators.png) | [Сравнение](2026-10-28/structure_only/mlp_comparison.png) · [Устойчивость](2026-10-28/mlp_robustness/comparison.png) |

## Композиция масок на синусоидах

![Знакомые и новые пары в первом опыте NF-VAE](../../sine_mask_vae/results/v1/combinations.png)

- **Первый NF-VAE** — [обучение](../../sine_mask_vae/results/v1/training.png) и [результаты](../../sine_mask_vae/results/v1/experiment.png).
- **Поиск по z** — [градиентный](../../sine_mask_vae/results/latent_search_v1/curves.png) и [без градиента](../../sine_mask_vae/results/latent_sampling_v1/curves.png).
- **Бюджет поиска** — [анализ от 26 октября](2026-10-26/structural_search.svg) и [пять графиков по сохранённым сводкам VAE Solver](../vae_solver/README.md).
- **Исходный MADE** — [частоты предложений](2026-11-03/sine_current_structures.svg) и [успех поиска](2026-11-03/sine_current_results.svg).
- **Сравнение на общем банке** — [сходимость NF-VAE](2026-11-03/sine_ar_repair/vae_training.svg), [покрытие](2026-11-03/sine_ar_repair/coverage.svg), [доля успехов](2026-11-03/sine_ar_repair/comparison.svg) и [таблица CSV](2026-11-03/sine_ar_repair/comparison.csv).

## Перенос и контрольные опыты

| Задача | Структуры и метрики |
|---|---|
| Dynamic Signal, пять банков | [Полученные индексаторы](2026-11-03/dsd_indexators_obtained.svg) · [Точность](dynamic_signal_v1/bank_repeats/comparison.png) · [Recall](dynamic_signal_v1/bank_repeats/recall.png) |
| MNIST и Fashion-MNIST | [Маски](real_image_ar/v1/masks.png) · [Сравнение](real_image_ar/v1/primary_comparison.png) · [Результаты по парам классов](real_image_ar/v1/per_pair.png) |
| Семейства tanh | [Обучение](2026-11-02/generative_structure_transfer/learning.png) · [Сравнение](2026-11-02/generative_structure_transfer/comparison.png) · [Бюджет](2026-11-02/generative_structure_transfer/budget.png) |
| Локальные минимумы | [Вероятность попадания](2026-11-02/basin_structure_transfer/basin_probability.png) · [Причины неудач](2026-11-02/basin_structure_transfer/failure_funnel.png) |
| Случайный поиск | [Маски](2026-11-03/random_structure_search/obtained_masks.svg) · [Поиск и перенос](2026-11-03/random_structure_search/search_and_transfer.svg) |
