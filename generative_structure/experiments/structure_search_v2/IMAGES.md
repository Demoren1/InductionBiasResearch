# NF-VAE для масок изображений

[Отчёт за 28 октября](../../reports/pilots/STRUCTURE_TRANSFER_2026-10-28.md) ·
[Примеры индексаторов](../../reports/pilots/STRUCTURE_TRANSFER_INDEXATORS_2026-10-28.md) ·
[Сравнение методов](../../reports/assets/2026-10-28/structure_transfer/image_comparison.png) ·
[Итоговые метрики](../../reports/data/structure_search_v2/study_summary.json)

В задачах MNIST и Fashion-MNIST к одному изображению добавляют семь
отвлекающих. Из перемешанных входов нужно выбрать 64 позиции.
Для этой серии используется [MaskVAE](distractor_prior.py) с общим
NF-энкодером. [Синтетический опыт](README.md) использует другую реализацию.
Для [авторегрессии на одиночных изображениях](../real_image_ar/README.md)
есть отдельный протокол.

## Порядок запуска

Команды выполняются из `generative_structure/`. Первая команда загружает
оба датасета. Затем нужны CUDA и свободное место под новые банки.
Они будут записаны в `experiments/structure_search_v2/runs/`.

```bash
base=experiments/structure_search_v2
python3 "$base/download.py"
for ds in MNIST FashionMNIST; do
  python3 "$base/distractor_bank.py" --dataset "$ds" --version v3 --balanced
  python3 "$base/distractor_fit.py" --dataset "$ds" --version v3 --stage pretrain
  python3 "$base/distractor_fit.py" --dataset "$ds" --version v3 --stage tune
  python3 "$base/functional_ablation.py" --dataset "$ds" --parent-version v3 --version v4
  python3 "$base/component_proposal.py" --dataset "$ds"
  python3 "$base/distractor_bank.py" --dataset "$ds" --version v5 --balanced \
    --pool-from "$base/runs/distractor_${ds}_v4/component_proposal.npz"
  python3 "$base/distractor_prior.py" --dataset "$ds" --version v5 --plain
  python3 "$base/distractor_fit.py" --dataset "$ds" --version v5 --stage pretrain
done
```

В v3 отбирались частичные решения, в v4 по абляциям и ковариациям
оценивалась полезность координат. В v5 повторный поиск в сокращённом
наборе дал 416 сетей для обучения NF-VAE на каждый датасет.

Перед первой калибровкой v5 из v3 переносятся две настройки для плотных
моделей, поскольку разбиения совпадают. Уже откалиброванные запуски
пропускайте. В примере открытие с `"x"` защищает существующий файл.

```bash
python3 - <<'PYSETTINGS'
import json
from pathlib import Path

root = Path("experiments/structure_search_v2/runs")
for dataset in ["MNIST", "FashionMNIST"]:
    parent = root / f"distractor_{dataset}_v3"
    out = root / f"distractor_{dataset}_v5"
    rows = json.loads((parent / "tuning.json").read_text())
    dense = [r for r in rows if r["method"] in {"dense_adam", "dense_sgd"}]
    with (out / "tuning.json").open("x") as stream:
        json.dump(dense, stream, indent=2)
PYSETTINGS

for ds in MNIST FashionMNIST; do
  python3 experiments/structure_search_v2/distractor_fit.py --dataset "$ds" --version v5 --stage calibrate_prior
  python3 experiments/structure_search_v2/distractor_fit.py --dataset "$ds" --version v5 --stage evaluate
done
```

Здесь целевые задачи оценивает `distractor_fit.py`. Файл `feature_fit.py`
используется как библиотека. В его раннем отдельном интерфейсе
`--stage evaluate` не реализован.

Общие графики объединяют [синтетический эксперимент](README.md) с обеими
сериями на изображениях. Когда готовы все три запуска, их можно пересобрать
командами ниже. Они обновляют графики в папке отчёта.

```bash
python3 experiments/structure_search_v2/study_results.py
python3 experiments/structure_search_v2/study_structure_examples.py
```

[Контроль с масками без численных признаков](../structure_only_v1/README.md)
использует результаты v3 и v5. Код взят из `fcfa8368:experiments/structure_search_v2/`.
