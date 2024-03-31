# Steel Plate Defect Prediction

[Kaggle](https://www.kaggle.com/competitions/playground-series-s4e3/data)

Can separate classifiers handle plates with zero or multiple defects?

Как классифицировать пластины без дефектов и с несколькими дефектами?

All results are local. No Kaggle submission was made.

Все результаты получены локально. Прогнозы на Kaggle не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

**Holdout macro ROC AUC · 0.88372**

Of 19,219 training rows, 818 have no positive label and 21 have two. Seven independent probability estimates allow both cases. The same 64/16/20 split is used throughout. Only the middle split determines the model. Deeper trees and extra geometry each hurt validation slightly. Averaging the geometry model with the forest worked best. On the untouched fifth, Other_Faults was the hardest class (0.70023), well behind Stains (0.99010).

В 818 из 19 219 строк нет положительных меток, ещё в 21 строке их две. Поэтому для каждого дефекта рассчитываю отдельную вероятность. Разбиение 64/16/20 фиксировано. Модель выбираю по второй части. Увеличение глубины и добавление геометрических признаков по отдельности немного ухудшили результат. Лучшим оказалось среднее прогнозов леса и бустинга с геометрией. На отложенных 20% сложнее всего распознать Other_Faults (0,70023), проще всего Stains (0,99010).

| Trial / Опыт | Macro ROC AUC ↑ |
| --- | ---: |
| prior | 0.500000 |
| linear | 0.859612 |
| tree | 0.847777 |
| forest | 0.873898 |
| boost | 0.882391 |
| deep | 0.881058 |
| geometry | 0.881037 |
| blend | 0.883074 |
| holdout | 0.883721 |

## Reproduce / Повторить

Extract the linked competition archive into `data/`. Run with Python 3.12 from the repository root. The hashes identify the supplied snapshot. Later revisions may differ.

Распакуйте архив по ссылке в `data/`. Запускайте из корня проекта с Python 3.12. Контрольные суммы относятся к использованной версии архива и могут отличаться при обновлении данных.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_submission.py
diff trials.json output/trials.json
```

Local output / Локальные файлы — `output/submission.csv`, `output/trials.json`.

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
