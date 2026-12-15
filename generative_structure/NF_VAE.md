# NF-VAE для предсказания структуры сети

[Все направления](README.md) · [Маски Pattern](#pattern) · [Кодбук](#indexvae) · [Синусоиды](#sine) · [Сравнение с авторегрессией](#comparison)

NF здесь означает *Neural Functional*. Энкодер читает признаки обученной сети
с учётом перестановок скрытых нейронов. Для каждой исходной задачи он оценивает
параметры распределения скрытого кода `z`. Общий декодер по `z` выдаёт оценки
связей или номера групп весов. На новой задаче можно сэмплировать `z` или
искать его по качеству решения.

<a id="pattern"></a>
## 1. Как получить бинарную маску

В **Pattern** исходная сеть распознаёт четырёхбитный шаблон в строке из 11 бит.
[Сборщик](data/collect_pattern_maps.py) получает разреженные сети последовательным
удалением малых весов (IMP). На вход модели идут веса, градиенты и
[функциональные карты](pattern/bank/functional_maps.py).

1. [TaskEncoder](pattern/models/task_model.py) объединяет два [NF-слоя](pattern/models/nf.py)
   и [VAE-энкодер](pattern/models/vae_encoder.py).
2. [Общий декодер](pattern/models/shared_decoder.py) оценивает 88 связей матрицы
   11 × 8. [Выбор top-32](pattern/masks.py) оставляет 32 из них.
3. [Обучение](pattern/train.py) и [поиск по z](pattern/latent_evaluate.py)
   разделены. [Команды для CPU и GPU](pattern/README.md) включают короткий
   пример с конфигурацией `smoke.json`.

В [опыте от 13 октября](reports/FINAL_REPORT_2026-10-13.md) получилась точная
теплицева маска. На четырёх новых задачах соответствующие сети дали 83,22%
точности. Все восемь начальных предложений уже давали нужную структуру,
поэтому поиск по `z` не улучшил результат.

![Предсказанная и аналитическая маски Pattern](reports/assets/2026-10-13/pattern_masks.png)

В [Multimask](multimask/README.md) допустимы несколько эквивалентных масок.
В [Overlapping Groups](overlapping_groups/README.md) есть
[GroupedNF и MaskVAE](overlapping_groups/models/vae.py) для пересекающихся
групп признаков. Здесь важно различать качество восстановления входа и
качество новых предложений. [Проверка за 20 октября](reports/overlapping_groups/VAE_QUALITY_2026-10-20.md)
показала, что хорошая реконструкция ещё допускает частые нарушения структуры
при выборке случайных `z`. [Примеры масок](reports/overlapping_groups/figures/vae_v1_masks.png).

<a id="indexvae"></a>
## 2. Как перейти от маски к индексатору

[IndexVAE](pattern/codebook/models.py) использует тот же TaskEncoder.
Для каждой из 88 позиций он выдаёт пять оценок. Класс 0 отключает связь,
классы 1–4 выбирают одно из четырёх общих значений. Декодирование сохраняет
32 активные позиции. Номера классов задают структуру связывания.

[Отчёт за 28 октября](reports/pilots/PATTERN_CODEBOOK_2026-10-28.md) ·
[Обучение](reports/assets/2026-10-28/pattern_codebook/training.png) ·
[Полученные индексаторы](reports/assets/2026-10-28/pattern_codebook/indexators.png)

Команды для [протокола v4](pattern/codebook/protocol_v4.json) выполняются
из `generative_structure/`. Первая собирает банк, вторая обучает генератор.
Обе требуют вычислительных ресурсов.

```bash
python3 -m pattern.codebook.run --stage bank --protocol pattern/codebook/protocol_v4.json
python3 -m pattern.codebook.run --stage prior --protocol pattern/codebook/protocol_v4.json
```

В отдельном [контроле для MLP](experiments/shared_codebook_mlp_v1/README.md)
VAE получает только извлечённые индексаторы. Там распределяются 512 позиций
по 32 группам. [Результаты](reports/pilots/STRUCTURE_ONLY_2026-10-28.md)
относятся к одной общей структуре.

<a id="sine"></a>
## 3. Как составить новую маску из знакомых частей

Для двух синусоидальных нейронов нужна маска 8 × 2.
В [модуле модели](sine_mask_vae/models.py) находятся `GroupedNF`, `MaskVAE`
и `partwise_forward`. Последняя функция заменяет часть скрытого кода,
относящуюся к другому выходу, и учит восстанавливать свой столбец.
Так декодер может комбинировать части, которые прежде не встречались вместе.

- [Заметки о поиске по случайным маскам](reports/random_mask_vae/README.md) объясняют переход к [partwise-обучению](reports/random_mask_vae/ACCEPTED_VARIANT.md). Сохранились описание и рисунки, а код опорной реализации находится в `sine_mask_vae/`.
- [Первый прогон v1](sine_mask_vae/results/v1/REPORT.md) дал 38,54% успешных поисков против 37,70% у независимой выборки по частотам частей. [Динамика обучения](sine_mask_vae/results/v1/training.png) · [Новые сочетания](sine_mask_vae/results/v1/combinations.png).
- Для замороженного декодера сравнивались [градиентный поиск по z](sine_mask_vae/results/latent_search_v1/REPORT.md) и [сэмплирование](sine_mask_vae/results/latent_sampling_v1/REPORT.md). Доступны [обе реализации и команды](sine_mask_vae/README.md).
- В серии [VAE Solver](reports/vae_solver/README.md) менялись бюджет и способ выбора предложений. В [сравнении при равном бюджете](reports/vae_solver/results/RESULTS.md) partwise VAE достиг 259 успехов из 384. Разные протоколы нельзя напрямую ранжировать по проценту успеха.

<a id="comparison"></a>
## 4. NF-VAE и авторегрессия на одном банке

В ноябре [снова обучили обе модели](experiments/sine_ar_repair_v1/models.py)
на одном банке из 244 решений. Для новых комбинаций partwise NF-VAE получил
**86,20%**, авторегрессионная модель с шумом другого выхода — **85,16%**.
Для знакомых комбинаций результаты составили 89,06% и 88,54% соответственно.
Границы двух частей заданы архитектурой. Проверены четыре новые пары,
поэтому вывод ограничен этой задачей.

[Протокол и запуск](experiments/sine_ar_repair_v1/README.md) ·
[Подробный разбор](reports/studies/SINE_AR_REPAIR_2026-11-03.md) ·
[Таблица](reports/assets/2026-11-03/sine_ar_repair/comparison.csv) ·
[Влияние KL на обучение](reports/assets/2026-11-03/sine_ar_repair/vae_training.svg)

![Сравнение NF-VAE, MADE и простых генераторов](reports/assets/2026-11-03/sine_ar_repair/comparison.png)

## 5. NF-VAE в опытах со скрытой структурой

В [синтетическом опыте](experiments/structure_search_v2/README.md)
[NFVAE](experiments/structure_search_v2/nf_prior.py) объединяет отдельные
NF-энкодеры и общий декодер. [Примеры индексаторов](reports/assets/2026-10-28/structure_transfer/synthetic_indexators.png)
показывают, как после выравнивания выглядят предсказанные группы.

Для [MNIST и Fashion-MNIST с отвлекающими изображениями](experiments/structure_search_v2/IMAGES.md)
применяли [общий NF-энкодер](experiments/structure_search_v2/distractor_prior.py).
В [контрольном опыте](experiments/structure_only_v1/README.md) на вход подавали
только маски. [Сравнение методов](reports/pilots/STRUCTURE_TRANSFER_2026-10-28.md) ·
[Индексаторы и маски на конкретных примерах](reports/pilots/STRUCTURE_TRANSFER_INDEXATORS_2026-10-28.md).
