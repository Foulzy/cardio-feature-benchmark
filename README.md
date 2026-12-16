# cardio-feature-benchmark

Воспроизводимый бенчмарк методов оценки важности признаков на кардиологических данных. Streamlit показывает ROC-AUC, коэффициент Спирмена, таблицу и график двух рейтингов. CSV скачивается из сохранённого прогона.

## Данные

Используем [Heart Disease, UCI](https://archive.ics.uci.edu/dataset/45/heart+disease), подвыборку Cleveland (`processed.cleveland.data`). Основной исследователь Cleveland — Robert Detrano, M.D., Ph.D. Ссылка для цитирования датасета [10.24432/C52P](https://doi.org/10.24432/C52P).

Файл содержит 303 наблюдения и 13 исходных признаков. В исходной метке `num` значение `0` оставляем как `0`, значения 1–4 объединяем в класс `1`. В `ca` есть четыре пропуска, в `thal` — два. Загрузчик сохраняет строки с пропусками, а значения для заполнения рассчитывает пайплайн по обучающей выборке.

| Тип для пайплайна | Колонки |
| --- | --- |
| Числовые | `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca` |
| Категориальные | `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `thal` |

`ca` — число крупных сосудов, окрашенных при флюороскопии (от 0 до 3 по словарю UCI). В прототипе используем его как числовой счётчик. Исходный CSV исключён из Git. Его SHA-256 — `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`.

## Установка и запуск

Из корня репозитория с Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p data
curl -fL https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data -o data/processed.cleveland.data
.venv/bin/python -m cardio_benchmark.data
.venv/bin/python -m streamlit run app.py
```

PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data | Out-Null
curl.exe --fail --location --output data/processed.cleveland.data https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data
.\.venv\Scripts\python.exe -m cardio_benchmark.data
.\.venv\Scripts\python.exe -m streamlit run app.py
```

В сводке загрузчика ожидаются 303 строки, 13 признаков, 164 строки класса 0 и 139 строк класса 1.

## Сценарий проверки

1. Убедитесь, что в боковой панели указан Cleveland. Оставьте seed 42, отложенную долю 0.2 и 10 перестановок.
2. Нажмите «Запустить сравнение». Проверьте ROC-AUC, Спирмена, таблицу из 13 строк и график с двумя методами.
3. Скачайте CSV дважды. В обоих файлах должны быть одни и те же 26 строк в формате `method,feature,importance,rank`. Номер запуска на экране остаётся прежним.

Автоматические тесты запускаются из корня репозитория тем же Python, которым установили зависимости.

```bash
python -m pip install pytest
python -m pytest -q
```

## API общего прогона

```python
from cardio_benchmark.benchmark import BenchmarkConfig, run_benchmark

result = run_benchmark(BenchmarkConfig(seed=42, test_size=0.2, n_repeats=10))
result.rankings.to_csv("feature_rankings.csv", index=False)
```

`BenchmarkConfig` также принимает `data_path`. `BenchmarkResult` содержит `rankings` (DataFrame), `roc_auc`, `spearman` и `config`. Оба метода используют один обученный пайплайн. Ранг 1 означает самую высокую важность, равные оценки получают среднее место. Если ранги хотя бы одного метода одинаковы, `spearman` возвращается как `None`.

### SHAP для общего прогона

Установите дополнительную зависимость после основной установки проекта.

```bash
python -m pip install -e ".[shap]"
```

```python
from cardio_benchmark.benchmark import BenchmarkConfig, run_benchmark

result = run_benchmark(BenchmarkConfig(include_shap=True))
result.rankings[result.rankings["method"] == "shap"].to_csv("shap_cleveland.csv", index=False)
```

TreeSHAP рассчитывает вклады в вероятность класса `1` на отложенной выборке. Для каждого наблюдения сначала суммируются знаковые вклады one-hot колонок исходного признака. В рейтинг идёт среднее абсолютное значение этой суммы по наблюдениям. Столбцы рейтинга совпадают с форматом MDI и Permutation Importance. Поле `spearman` описывает согласие MDI и Permutation Importance.
## ML1. Валидация и перенос между центрами

После установки и загрузки Cleveland запустите из корня проекта в активном окружении. Первая команда нужна только для внешней проверки. Архив [UCI Heart Disease](https://doi.org/10.24432/C52P) читается локально без распаковки.

```bash
curl -fL https://archive.ics.uci.edu/static/public/45/heart+disease.zip -o data/heart.zip
python -m cardio_benchmark.evaluation
python -m pytest -q
```

В Windows используйте curl.exe. SHA-256 проверенного архива — b17cd273da9ce1caa4710fce80227ea454d4dbf9fcbc8e6a9121672751563adc.
Результаты ниже получены с Python 3.13.7 и scikit-learn 1.9.1.

| Этап Cleveland | Строк | Класс 0 | Класс 1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Обучение | 181 | 98 | 83 | — |
| Валидация | 61 | 33 | 28 | 0.896645 |
| Повторное обучение на первых двух частях | 242 | 131 | 111 | — |
| Тест | 61 | 33 | 28 | 0.933983 |

1. Сначала резервируем 20% для теста, затем 25% остатка для валидации. Оба разбиения стратифицированы по бинарной цели с seed 42. Из-за округления вверх получаем 181/61/61. Индексы зависят от порядка строк.
2. На 181 строке определяем медианы, моды, категории и обучаем 100 деревьев. На 61 валидационной строке оцениваем ранжирование по вероятности класса 1. Для сравнения настроек вызывайте только fit_development из модуля evaluation. В этом прогоне настройки фиксированы.
3. После выбора настроек заново обучаем весь пайплайн на 242 строках. Именно эта модель используется в стандартном сценарии 80/20. Валидационная и тестовая оценки относятся к разным обученным моделям. Их разность сама по себе не доказывает улучшение.
4. Финальные 61 строка служат для ROC-AUC и Permutation Importance. Не подбирайте по ним признаки или seed. При таком объёме один запуск даёт лишь точечную оценку. Разбиение выполнено по строкам, идентификаторов для проверки пересечения пациентов нет.

Для ML2–ML4 после загрузки x, y и импорта функции и списков колонок из model и data используйте один результат.

```python
result = train_random_forest(x, y, NUMERIC_FEATURES, CATEGORICAL_FEATURES)
forest = result.pipeline.named_steps["rf"]
pairs = list(zip(result.transformed_to_original, forest.feature_importances_, strict=True))
```

Для MDI суммируйте веса всех выходов одного признака, например четыре выхода cp дают один вес cp. Для перестановок используйте result.pipeline, result.x_test и result.y_test.

### Внешняя проверка и масштабирование

| Файл UCI processed | Строк | Класс 0 | Класс 1 | ROC-AUC |
|---|---:|---:|---:|---:|
| hungarian | 294 | 188 | 106 | 0.887947 |
| switzerland | 123 | 8 | 115 | 0.759783 |
| va | 200 | 51 | 149 | 0.714107 |

Всего 920 исходных строк в четырёх центрах. Повторно Cleveland из ZIP не читаем. Каждый внешний набор проходит через уже обученный пайплайн отдельно. Код проверяет размер и диапазон цели. Во внешних файлах считаем нули в chol и trestbps пропусками по рабочему допущению. В Switzerland после этого отсутствует весь chol, а оценка опирается лишь на 8 отрицательных примеров. В Hungarian отсутствует 291 из 294 значений ca, в VA — 198 из 200. Различия в заполненности и составе групп ограничивают сравнение. Это учебный эксперимент.

Для расширения обучения сначала сверить кодировки и проверить дубликаты между источниками. Затем по очереди оставлять один центр целиком для теста, на остальных проводить внутреннюю валидацию с группировкой по центру. Сравнить полный набор с вариантом без часто отсутствующих колонок на одинаковых разбиениях. Хранить источник отдельно от признаков, фиксировать версии данных и индексы. При росте числа категорий измерить память плотного one-hot и проверить разреженное представление. Распараллеливать либо прогоны, либо деревья, чтобы не перегружать процессор.
