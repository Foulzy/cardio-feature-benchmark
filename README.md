# cardio-feature-benchmark

Воспроизводимый бенчмарк методов оценки важности признаков на кардиологических данных. Streamlit показывает ROC-AUC, коэффициент Спирмена, таблицу и график двух рейтингов, а также распределение выбранного числового признака и его корреляции внутри классов. CSV скачивается из сохранённого прогона.

## Данные

Используем [Heart Disease, UCI](https://archive.ics.uci.edu/dataset/45/heart+disease), подвыборку Cleveland (`processed.cleveland.data`). Основной исследователь Cleveland — Robert Detrano, M.D., Ph.D. Ссылка для цитирования датасета [10.24432/C52P](https://doi.org/10.24432/C52P).

Файл содержит 303 наблюдения и 13 исходных признаков. В исходной метке `num` значение `0` оставляем как `0`, значения 1–4 объединяем в класс `1`. В `ca` есть четыре пропуска, в `thal` — два. Загрузчик сохраняет строки с пропусками, а значения для заполнения рассчитывает пайплайн по обучающей выборке.

| Тип для пайплайна | Колонки |
| --- | --- |
| Числовые | `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca` |
| Категориальные | `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `thal` |

`ca` — число крупных сосудов, окрашенных при флюороскопии (от 0 до 3 по словарю UCI). В прототипе используем его как числовой счётчик. Исходный CSV исключён из Git. Его SHA-256 — `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`. Экран Streamlit при отсутствии файла скачивает Cleveland по ссылке UCI и сверяет эту контрольную сумму.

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
4. В блоке «Данные внутри классов» выберите `age`. Убедитесь, что бокс-плот показывает оба класса, а соседний график сравнивает корреляции с другими числовыми признаками отдельно для каждого класса. Переключите признак и проверьте, что оба графика обновились.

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
