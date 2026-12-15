# Генерация масок и структуры: материалы сентября 2026

Компактная подборка исходного кода из `5d74d530`. Ранний пакет `meta_pattern` восстановлен из `03c213b2`. Здесь сохранены только точки запуска и нужные им модули. Отчёты и [графики за 19 сентября](../reports/assets/2026-09-19/) находятся в соседнем каталоге `reports/`. Веса, датасеты и банки карт важности в подборку не входят.

## Состав и входные данные

### Pattern: agreement декодеров VAE

- `pattern/evaluation/train_agreement_vaes.py` обучает две VAE на top-10% карт важности для 12 обучающих паттернов из OOD-разбиения. По умолчанию нужны `pattern/outputs/ood/split_seed_42/split.json` и `pattern/outputs/checkpoints/pattern_<паттерн>/importance.pt`.
- `pattern/evaluation/run_cross_pattern_agreement.py` обучает отдельные VAE для восьми пар паттернов, затем ищет согласованные латенты и отдельно оценивает найденные маски. Помимо исходных `importance.pt`, для каждого паттерна нужны `protocol.json` и все объявленные им `chunk_NNN.pt` в `pattern/outputs/cross_pattern_agreement_20260919/bank/pattern_<паттерн>/`. Протокол задаёт `n_extra` и `chunk_size`; каждый чанк должен содержать поля `pattern`, `importance`, `val_loss`. Выбор масок использует исходный банк и дополнительные чанки.
- `pattern/evaluation/run_multi_pattern_agreement.py` оптимизирует согласие от трёх до десяти декодеров. Ему нужны уже обученные модели из стандартного каталога `pattern/outputs/cross_pattern_agreement_20260919/`. Для него сначала выполните стадию `train` кросс-паттернного запуска для всех восьми пар. Этот entry point читает стандартный каталог моделей и не имеет собственного параметра `--root`.

`train_agreement_vaes.py` — самостоятельный запуск VAE для разбиения из `split.json`; он не является предварительным шагом для `run_cross_pattern_agreement.py`, который обучает свои модели по паттернам.

### Generated parameter sharing

`pattern/bilevel_mask/run_generated_sharing.py` запускает генератор схем совместного использования параметров на синтетических последовательностях длины 32. Данные задач генерируются в коде; внешний датасет не требуется. Выходной каталог должен быть новым: запуск сохраняет туда checkpoint, `summary.json`, `RESULTS.md` и график. По умолчанию используются ограничения `filter_dim == pattern_len`, `hidden == seq_len - pattern_len + 1` и `k_active == pattern_len * hidden`.

### Ранний Full-U генератор `meta_pattern`

`meta_pattern/train.py` обучает генератор матриц `U`, заданный длиной бинарного паттерна; `meta_pattern/evaluate.py` оценивает сохранённый checkpoint. Паттерны, задачи и выборки создаются программно, внешние данные не нужны. В конфигурации по умолчанию длины 3–8 участвуют в обучении, поэтому это не протокол проверки обобщения на не виденные длины.

## Требования

Python 3.10 или новее. Используются PyTorch и NumPy; Pattern agreement также требует SciPy, а generated sharing создаёт график с Matplotlib. CUDA необязательна для кода, но рекомендована для полных запусков. Внешние входные файлы и программные зависимости в подборку не включены.

## Запуск

Команды выполняются из этого каталога:

```bash
cd generative_structure/september
```

Отдельное обучение двух VAE на OOD-разбиении (нужны файлы из раздела выше):

```bash
python pattern/evaluation/train_agreement_vaes.py --device cuda
```

Три стадии для одной пары в кросс-паттернном запуске:

```bash
python pattern/evaluation/run_cross_pattern_agreement.py --pair-index 0 --stage train --device cuda
python pattern/evaluation/run_cross_pattern_agreement.py --pair-index 0 --stage search --device cuda
python pattern/evaluation/run_cross_pattern_agreement.py --pair-index 0 --stage evaluate --device cuda
```

Обучение моделей для всех пар, необходимое для multi-pattern поиска:

```bash
for i in {0..7}; do
  python pattern/evaluation/run_cross_pattern_agreement.py --pair-index "$i" --stage train --device cuda
done
```

Multi-pattern поиск для группы 0, трёх моделей и реплики 0:

```bash
python pattern/evaluation/run_multi_pattern_agreement.py --group-index 0 --size 3 --replicate 0 --device cuda
```

Generated parameter sharing и ранний Full-U генератор:

```bash
python -m pattern.bilevel_mask.run_generated_sharing --output pattern/outputs/generated_sharing/seed42 --device cuda

python -m meta_pattern.train --out meta_pattern/outputs/early-u --method generator --device cuda
python -m meta_pattern.evaluate --checkpoint meta_pattern/outputs/early-u/best.pt --out meta_pattern/outputs/early-u/evaluation.json --device cuda
```

Полные запуски VAE и мета-обучения затратны по времени. Стадии agreement и генерируемые отчёты создают артефакты только в каталогах `pattern/outputs/` или по указанному пути `--output`/`--out`.

## Отчёты

- [Итоговый отчёт от 19 сентября](../reports/FINAL_REPORT_2026-09-19.md)
- [Сводка по генератору U от 25 сентября](../reports/GENERATOR_U_SUMMARY_2026-09-25.md) — отчёт о более позднем эксперименте на MNIST8m; ранний код `meta_pattern` выше является отдельным направлением.
