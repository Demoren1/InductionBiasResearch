# Скрипты завершённых серий

Исходный код доступен в [ревизии 6672694e](https://github.com/Demoren1/InductionBiasResearch/commit/6672694e07dadb4d27ea64580b1e49a1b3191f2a).
Сохранены описания, протоколы и компактные результаты. Сведения о локальных
данных приведены [отдельно](README.md).

| Каталог в `experiments/` | Удалённые модули | Назначение |
|---|---|---|
| `general_signature_v1` | `__init__.py`, `execute.py`, `plots.py`, `prepare.py`, `score.py` | Перенос на общей синтетике |
| `mnist_dense_sample_size_v1` | `__init__.py`, `fit.py`, `prepare.py` | Влияние объёма MNIST |
| `paper_recovery_comparison_v1` | `__init__.py`, `finalize.py`, `prepare.py`, `source.py`, `workers.py`, `workflow.py` | Сравнение восстановления для статьи |
| `omniglot_constructive_v1` | `__init__.py`, `run.py` | Конструктивное восстановление на Omniglot |
| `srr_approx_v1` | `cycle_pilot.py`, `sparse_scale_pilot.py` | Пилотные сравнения декодера и разреженного масштаба |

Для восстановления кода из корня проекта оставьте в команде нужные пути.
Команда возвращает файлы в рабочую директорию, сохраняя текущие README.

```bash
git restore --source=6672694e07dadb4d27ea64580b1e49a1b3191f2a --worktree -- \
  ':(glob)experiments/general_signature_v1/*.py' \
  ':(glob)experiments/mnist_dense_sample_size_v1/*.py' \
  ':(glob)experiments/paper_recovery_comparison_v1/*.py' \
  ':(glob)experiments/omniglot_constructive_v1/*.py' \
  experiments/srr_approx_v1/cycle_pilot.py \
  experiments/srr_approx_v1/sparse_scale_pilot.py
```
