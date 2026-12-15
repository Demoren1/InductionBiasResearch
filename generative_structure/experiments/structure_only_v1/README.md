# VAE с доступом только к маскам

[Отчёт](../../reports/pilots/STRUCTURE_ONLY_2026-10-28.md) ·
[Маски](../../reports/assets/2026-10-28/structure_only/image_masks.png) ·
[Результаты](../../reports/assets/2026-10-28/structure_only/image_control.png)

Контрольный опыт к [NF-VAE на изображениях](../structure_search_v2/IMAGES.md).
В `prior.py` энкодер получает маски из банка v3. Каналы с численными
признаками сети обнулены. Дополнительно сравниваются маски со случайно
перемешанными позициями. Для общих базовых методов используются результаты v5.

Сначала выполните [v3–v5](../structure_search_v2/IMAGES.md) для обоих
датасетов. Далее из `generative_structure/` запустите следующие команды.

```bash
base=experiments/structure_only_v1
for ds in MNIST FashionMNIST; do
  bank="experiments/structure_search_v2/runs/distractor_${ds}_v3/good_bank.npz"
  python3 "$base/prior.py" --bank "$bank" --out "$base/runs/$ds" --inputs 1568
  python3 "$base/prior.py" --bank "$bank" --out "$base/runs/${ds}_shuffled" --inputs 1568 --shuffle
  python3 "$base/run.py" --dataset "$ds" --stage calibrate
  python3 "$base/run.py" --dataset "$ds" --stage evaluate
done
```

Скрипт `python3 experiments/structure_only_v1/results.py` строит общий
отчёт. Для него нужны ещё и результаты [серии MLP v2](../shared_codebook_mlp_v1/README.md).
Источники взяты из `fcfa8368:experiments/structure_only_v1/`.
