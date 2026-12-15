# IndexVAE для MLP с общими весами

[Результаты](../../reports/pilots/STRUCTURE_ONLY_2026-10-28.md) ·
[Матрицы назначений](../../reports/assets/2026-10-28/structure_only/mlp_indexators.png) ·
[Проверка устойчивости](../../reports/pilots/MLP_ROBUSTNESS_2026-10-28.md)

Контроль для NF-VAE от 28 октября 2026 года. В этой версии энкодер получает
только дискретные назначения. В MLP с 32 входами и 16 скрытыми нейронами
нужно распределить 512 весов по 32 группам. [Скрипт подготовки](source.py)
обучает исходные сети и выравнивает найденные группы между задачами.
[IndexVAE](run.py) учится на полученных индексаторах. На новой задаче
заново обучаются 32 численных значения.

Из `generative_structure/` выполните по порядку команды для серии v2.
Для полного запуска нужен GPU. Результаты записываются в `runs/v2/`.

```bash
python3 experiments/shared_codebook_mlp_v1/source.py --steps 8192 --version v2
python3 experiments/shared_codebook_mlp_v1/run.py --stage prior
python3 experiments/shared_codebook_mlp_v1/run.py --stage calibrate
python3 experiments/shared_codebook_mlp_v1/run.py --stage evaluate
```

В дополнительных сериях проверялись tanh и ReLU с шумом и без него.
Скрипт отрисовки читает все три запуска и обновляет
[графики](../../reports/assets/2026-10-28/mlp_robustness/).

```bash
python3 experiments/shared_codebook_mlp_v1/robustness.py
python3 experiments/shared_codebook_mlp_v1/robustness_results.py
```

Источники взяты из `fcfa8368:experiments/shared_codebook_mlp_v1/`.
Во всех задачах этой серии истинный индексатор общий, поэтому важен
контроль с переносом целого индексатора из исходного банка.
