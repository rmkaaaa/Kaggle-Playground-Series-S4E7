# Insurance cross-selling

[Data / Данные](https://www.kaggle.com/competitions/playground-series-s4e7/data)

Can vehicle history help rank insurance interest? / Как история автомобиля помогает оценить интерес к страховке?

All results are local. Nothing was submitted to a competition.

Все результаты получены локально. Заявки на соревнования не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Проверка · ROC AUC 0.874939

The slow categorical booster ranked responses best. Threshold 0.30 is used only for the confusion matrix. The export retains probabilities for all 7,669,866 test IDs.

Лучший результат дал бустинг с категориальными разбиениями и малым шагом. Порог 0,30 используется только для матрицы ошибок. Для всех 7 669 866 тестовых ID сохраняются вероятности.

A uniform sample of 500,000 rows is split into 320,000 training, 80,000 validation and 100,000 holdout rows. Single-feature probes use smoothed rates. Category maps are learned on each fitting split. Final training uses the same 500,000 rows, followed by batch prediction across the entire test file.

Случайная выборка из 500 000 строк разделена на 320 000 для обучения, 80 000 для выбора и 100 000 для проверки. Отдельные признаки проверяются сглаженными частотами. Категории определяются заново на каждом обучающем наборе. Финальное обучение использует все 500 000 строк выборки, затем прогноз строится для полного теста.

| Validation / Валидация | ROC AUC |
| --- | ---: |
| prior | 0.500000 |
| only_Gender | 0.540854 |
| only_Age | 0.705193 |
| only_Driving_License | 0.500644 |
| only_Region_Code | 0.626233 |
| only_Previously_Insured | 0.763252 |
| only_Vehicle_Age | 0.679609 |
| only_Vehicle_Damage | 0.774372 |
| only_Annual_Premium | 0.568484 |
| only_Policy_Sales_Channel | 0.719516 |
| only_Vintage | 0.557549 |
| logit | 0.814841 |
| tree4 | 0.837959 |
| tree9 | 0.853777 |
| tree16 | 0.833882 |
| extra | 0.858345 |
| small | 0.861763 |
| medium | 0.870078 |
| wide | 0.871254 |
| cat | 0.870366 |
| l2 | 0.872577 |
| slow | 0.873154 |
| pair | 0.872918 |
| three | 0.871330 |

## Reproduce / Повторить

Put the source files in `data/` and run from the repository root with Python 3.12. Outputs stay in `output/`.

Поместите исходные файлы в `data/` и выполните команды из корня проекта с Python 3.12. Результаты сохраняются в `output/`.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_output.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
