# HW3 · Journey to Springfield

Определяем одного из 42 персонажей «Симпсонов» по кадру из мультсериала.

**Public micro-F1 — 0,98000.** На валидации — 0,99172 (26 ошибок на 3 140 изображениях). [Посылка № 59771158](https://www.kaggle.com/competitions/mipt-dafe-ml-2026-simpsons/submissions) от 12 декабря 2026 года. Команда Kaggle — Dmitriy Aleksandrov.

[Отчёт и эксперименты](reports/report.md) · [Прогнозы для Kaggle](submission.csv) · [Конфигурация](configs/final.json)

## Решение

Мы дообучили две EfficientNet-B2 с весами ImageNet и разными аугментациями. Для первой сети используем исходное изображение. Для второй усредняем логиты исходного кадра и его горизонтального отражения. Затем усредняем вероятности двух сетей и выбираем класс с максимальной вероятностью.

![Кривые обучения и валидации](reports/figures/curves.png)

## Как получить CSV

Из каталога `hw3/` установите зависимости. Распакуйте [данные соревнования](https://www.kaggle.com/competitions/mipt-dafe-ml-2026-simpsons/data) так, чтобы появились `data/train/train/`, `data/test/testset/` и `data/sample_submission.csv`.

```bash
python -m pip install -r requirements.txt
python -m src.predict
```

Веса [первой](models/base.pt) и [второй](models/light.pt) моделей уже в репозитории. Скрипт создаёт `submission.csv` и проверяет порядок 991 идентификатора по образцу.

## Оценка и анализ ошибок

```bash
python -m src.evaluate
python -m src.figures
```

Первая команда считает micro-F1 на фиксированном разбиении, вторая строит графики, матрицу ошибок и Grad-CAM. На примерах ниже сравниваем карты для прогноза первой сети и метки из датасета. Шкала общая для двух карт в каждой строке.

![Разбор ошибок через Grad-CAM](reports/figures/targets.png)

## Обучение

```bash
python -m src.train
```

Обе модели обучаются последовательно. Конфигурация, история метрик и лучшие веса сохраняются в отдельный каталог `runs/`. Команды для дополнительных экспериментов приведены в [отчёте](reports/report.md).
