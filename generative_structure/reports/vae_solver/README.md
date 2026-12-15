# VAE Solver · 25–26 октября 2026 года

[Статья PDF](main.pdf) · [Общий отчёт за 26 октября](../FINAL_REPORT_2026-10-26.md) ·
[Реализация NF-VAE на синусоидах](../../sine_mask_vae/README.md) ·
[Ноябрьское сравнение с AR](../studies/SINE_AR_REPAIR_2026-11-03.md)

| Задача | Отчёт | Данные |
|---|---|---|
| Синусоиды и tanh, бюджет поиска | [Основные результаты](results/RESULTS.md) | [JSON](results/summary.json) |
| Поиск кодбука | [Результаты](results/CODEBOOK_RESULTS.md) | [JSON](results/codebook_summary.json) |
| Скрытая структура | [Результаты](results/HIDDEN_STRUCTURE_RESULTS.md) | [JSON](results/hidden_structure_summary.json) |
| Устойчивость и два слоя | [Результаты](results/ROBUSTNESS_TWOLAYER_RESULTS.md) | [JSON](results/robustness_twolayer_summary.json) |

## Графики, восстановленные по сводкам

Оригиналы пяти рисунков не вошли в Git. При сборке подборки графики построены
заново по сохранённым числам. Оформление может отличаться от оригинала.
Обучение и оценка моделей заново не проводились.

- Из `summary.json` построены [сравнение при одном бюджете](results/figures/matched.png),
  [размерность и распределение бюджета](results/figures/scaling_allocation.png),
  [повторы на независимых банках](results/figures/budget_replication.png)
  и [контрольные опыты](results/figures/theory_controls.png).
- Из `codebook_summary.json` построен [график по кодбукам](results/figures/codebook.png).

Чтобы повторить построение из `generative_structure/`, выполните
`python3 reports/vae_solver/results/figures/build_figures.py`.
[Скрипту](results/figures/build_figures.py) нужны NumPy и Matplotlib.

PDF и сводки происходят из ревизии `eae6086`. Сведения об их восстановлении
есть в [историческом реестре](https://github.com/Demoren1/InductionBiasResearch/blob/fcfa83685510c682af1a8d075433d491ffd82430/archive/2026-11-03/restored_from_git.json).
Полный комплект LaTeX, исходный пакет `reproducibility/` и веса
в эту ревизию не входили.
