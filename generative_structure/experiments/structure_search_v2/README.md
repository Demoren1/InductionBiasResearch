# NF-VAE для скрытой перестановки входов

[Результаты](../../reports/pilots/STRUCTURE_TRANSFER_2026-10-28.md) ·
[Примеры индексаторов](../../reports/pilots/STRUCTURE_TRANSFER_INDEXATORS_2026-10-28.md) ·
[Опыты с изображениями](IMAGES.md)

Синтетические задачи имеют общую скрытую перестановку 64 входов.
В [NFVAE](nf_prior.py) каждый энкодер получает веса, градиенты и
функциональный отклик исходных решений. Он усредняет признаки по скрытым
координатам. Общий декодер выдаёт оценки для перестановки входов.

## Как устроен эксперимент

1. `scrambled_pattern.py` создаёт четыре исходные задачи и собирает первые решения. `scrambled_controls.py` даёт контрольные результаты для подбора шага плотного Adam.
2. `moment_proposal.py` оценивает начальную перестановку по статистикам исходных наблюдений. На стадии `bank` в `scrambled_transfer.py` из неё получают кандидатов, обучают их кодбуки и отбирают структуры.
3. На стадии `prior` модель учится предлагать перестановки. Отложенные решения используются для выбора модели.
4. `scrambled_evaluate.py` сначала настраивает численные методы на исходных задачах, затем проверяет перенос на восемь новых функций.

[Протокол исходных задач](scrambled_protocol.json) взят вместе с кодом из
`fcfa8368:experiments/structure_search_v2/`. [Сводка настроек NF-VAE](nf_vae_protocol.json)
составлена по коду при сборке этой подборки. Параметры обучения и оценки
задаются в самих скриптах.

## Запуск

Выполняйте команды из `generative_structure/`. Нужен PyTorch с CUDA.
Скрипты используют фиксированные каталоги внутри `experiments/structure_search_v2/runs/`.
Для повторения используйте отдельную копию, чтобы сохранить результаты предыдущего запуска.

```bash
cd generative_structure
python experiments/structure_search_v2/scrambled_pattern.py
python experiments/structure_search_v2/scrambled_controls.py
python experiments/structure_search_v2/moment_proposal.py
python experiments/structure_search_v2/scrambled_transfer.py --stage bank
python experiments/structure_search_v2/scrambled_transfer.py --stage prior
python experiments/structure_search_v2/scrambled_evaluate.py --stage calibrate
python experiments/structure_search_v2/scrambled_evaluate.py --stage evaluate
```

## Ограничения

Новые функции используют исходную перестановку входов. Перенос на новую
перестановку в этом опыте не проверялся. Начальная оценка по моментам
уже сужает поиск, поэтому результат относится ко всей процедуре.
