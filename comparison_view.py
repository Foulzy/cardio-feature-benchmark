"""Local-only CSV input and model comparison. Only aggregates persist in session state."""
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cardio_benchmark.comparison import (
    MODELS, RF, SOURCES, compare, example, final_score, split_rows,
)
from cardio_benchmark.local_csv import TableError, clean_training, deduplicate, read_minimized, prepare


def clear_lab():
    st.session_state.pop("comparison_report", None)
    st.session_state.upload_generation = st.session_state.get("upload_generation", 0) + 1


def sample_csv():
    rng = np.random.default_rng(42)
    temperature = rng.normal(100, 8, 160)
    temperature[4] = 900
    speed = rng.uniform(10, 35, 160)
    group = rng.choice(["A", "B", "C"], 160)
    defect = (temperature - .4 * speed + 3 * (group == "C") + rng.normal(0, 5, 160) > 93)
    return pd.DataFrame(dict(batch_id=np.arange(160), temperature=temperature.round(3),
                             speed=speed.round(3), line=group, defect=defect.astype(int))).to_csv(index=False)


def upload():
    if os.getenv("CARDIO_LOCAL_LAB") != "1":
        st.warning("Загрузка отключена в публичной версии.")
        return
    st.caption("Только учебные данные без персональных сведений. Файл передаётся локальному процессу Streamlit в памяти. Фильтр снижает риск идентификации, но не гарантирует анонимность.")
    with st.expander("Какие данные подходят и когда можно доверять результату"):
        st.write("Одна строка — один независимый объект. Цель имеет два класса. Примеры — дефект изделия, годность партии, успешное прохождение испытания. По каждому классу нужно не меньше 10 строк. Это техническая граница, для выводов нужны данные, представляющие будущие условия.")
        st.write("Признаки должны быть известны до исхода. Не загружайте личные сведения, медицинские карты, тексты и идентификаторы. Временные ряды и повторные измерения одних людей, устройств или партий требуют другого разбиения.")
        st.write("Высокая оценка на небольшой выборке может случайно меняться. Сравните с частотой класса, проверьте ошибки и повторите на независимой партии. Сильные связи между признаками могут уменьшать важность при перестановке.")
    st.download_button("Скачать пример CSV", sample_csv(), "example_defects.csv", "text/csv",
                       icon=":material/download:", on_click="ignore")
    uploaded = st.file_uploader("Таблица с заголовками · UTF-8 · до 1 МиБ", type=["csv"],
                                key=f'file_{st.session_state.get("upload_generation", 0)}')
    st.caption("От 50 до 5000 строк, до 32 столбцов, разделитель — запятая или точка с запятой. Для примера выберите defect и класс 1.")
    if uploaded is None:
        st.session_state.pop("comparison_report", None)
        return
    st.button("Удалить из сессии", on_click=clear_lab, icon=":material/delete:")
    if isinstance(uploaded.name, str) and not uploaded.name.lower().endswith(".csv"):
        raise TableError("Нужен файл с расширением .csv.")
    if isinstance(uploaded.size, int) and uploaded.size > 1024 * 1024:
        raise TableError("Файл больше 1 МиБ.")
    raw = uploaded.getvalue()
    frame, count = read_minimized(raw)
    token = sha256(raw).hexdigest()[:20]
    st.success(f"Строк {len(frame)} · исключено столбцов {count} · доступно {len(frame.columns)}")
    st.caption("Фильтр исключает типовые идентификаторы, контакты, свободный текст и константы. Уберите также косвенные идентификаторы и столбцы, по которым уже известен ответ.")
    possible = [c for c in frame if frame[c].nunique() == 2]
    if not possible:
        raise TableError("Нет колонки с двумя классами без пропусков.")
    target = st.selectbox("Что предсказываем", possible, index=len(possible)-1, key="target_"+token)
    key = token + str(frame.columns.get_loc(target))
    classes = sorted(frame[target].dropna().unique())
    positive = st.selectbox("Положительный класс", classes, index=1, key="positive_"+key)
    allowed = [c for c in frame if c != target]
    selected = st.multiselect("Какие признаки оставить", allowed, default=allowed, key="fields_"+key)
    if not selected:
        st.info("Добавьте хотя бы один столбец.")
        return
    unique, missing, duplicates = deduplicate(frame, target, selected)
    x, y = prepare(unique, target, positive, selected)
    st.subheader("Очистка данных")
    st.caption(f"Без цели исключено {missing} · полных дублей {duplicates} · до разбиения {len(x)} строк")
    categories = [k for k in x if x[k].dtype == object]
    codes = [k for k in x if k not in categories and x[k].nunique() <= 20]
    if codes:
        categories += st.multiselect("Числовые коды категорий (если есть)", codes, key="codes_"+key)
    policy = st.selectbox("Выбросы в обучающей части", ["Удалить · 1,5 IQR", "Удалить · 3 IQR", "Сохранить все"], key="policy_"+key)
    factor = {"Удалить · 1,5 IQR": 1.5, "Удалить · 3 IQR": 3., "Сохранить все": None}[policy]
    train = split_rows(x, y).train
    kept, audit = clean_training(x, y, train, categories, factor)
    st.info(f"Из {len(train)} обучающих строк исключено {len(train)-len(kept)}. Для fit осталось {len(kept)}. Валидация и тест сохранены целиком.")
    st.caption("IQR — расстояние между квартилями. Для чисел с 10 и более разными значениями отмечаем выход за границы Q1 − k × IQR и Q3 + k × IQR. В режиме сохранения показываем флаги 1,5 IQR. Редкий случай может быть важен, особенно в медицине. Не удаляйте его без обоснования.")
    st.caption("Пустые числовые ячейки заменяются медианой, категории — модой. Правила определяются только на строках для fit. При финальном обучении пересчитываются на объединённой части.")
    st.caption("В выгрузке имена заменяются кодами. Редкие категории объединяются по частотам только обучающей части.")
    audit.insert(1, "Столбец", selected)
    audit.insert(2, "Тип", ["Категория" if k in categories else "Число" for k in x])
    st.dataframe(audit,
                 hide_index=True, width="stretch")
    if not st.checkbox("Проверены состав данных и независимость строк. В таблице нет личных данных.", key="ok_"+key):
        return
    signature = sha256(repr((token, target, positive, selected, categories, factor)).encode()).hexdigest()
    return x, y, categories, signature, factor


def report_view(scores, table):
    st.subheader("Сравнение на валидации")
    st.dataframe(scores.round(4), hide_index=True, width="stretch")
    st.caption("ROC-AUC оценивает порядок прогнозов. AP — средняя точность по уровням полноты. Для обеих метрик больше лучше. Brier — средняя квадратичная ошибка вероятности, меньше лучше.")
    scores_plot = table.pivot(index="feature", columns="model", values="importance")
    scores_plot = scores_plot[scores["Модель"]].sort_values(RF)
    limit = max(.001, scores_plot.abs().to_numpy().max())
    fig = go.Figure(go.Heatmap(x=scores_plot.columns, y=scores_plot.index,
                               z=scores_plot.to_numpy(), zmin=-limit, zmax=limit,
                               colorscale=[[0, "#db5675"], [.5, "#e1ecf5"], [1, "#167c9f"]],
                               hovertemplate="%{y} · %{x}<br>Δ ROC-AUC %{z:.4f}<extra></extra>",
                               showscale=False, xgap=3, ygap=3))
    fig.update_layout(height=max(340, 26 * len(scores_plot)+160), margin=dict(l=0, r=0, b=0, t=0),
                      xaxis=dict(tickangle=-30, automargin=True), yaxis=dict(automargin=True, type="category"))
    st.subheader("Какие признаки важны разным моделям")
    st.caption("Перемешиваем каждый столбец 10 раз. Бирюзовый — качество снизилось, светлый — почти без изменений, розовый — качество выросло. Наведите курсор на клетку.")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    ranks = table.pivot(index="feature", columns="model", values="rank")[scores["Модель"]]
    st.dataframe(ranks.sort_values(RF), width="stretch")
    st.caption("Ранг 1 означает самый сильный вклад. У модели «Частота класса» прогноз постоянный, важности нулевые и места одинаковые.")
    st.download_button("Скачать важности CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       "importance.csv", "text/csv", on_click="ignore")
    st.download_button("Скачать метрики валидации", scores.to_csv(index=False).encode("utf-8-sig"),
                       "validation.csv", "text/csv", on_click="ignore")


def show_comparison(private=False):
    st.title("Свой датасет" if private else "Сравнение моделей")
    st.caption("Бинарная классификация  /  seed 42  /  60% обучение · 20% валидация · 20% тест")
    factor = None
    try:
        if private:
            data = upload()
            if data is None:
                st.session_state.pop("comparison_report", None)
                return
            x, y, categories, signature, factor = data
        else:
            source = st.selectbox("Источник", SOURCES)
            st.caption({"Cleveland": "Положительный класс — num от 1 до 4.",
                        "Wine": "Класс вина 0 против остальных двух классов.",
                        "Wisconsin": "Бинарный пример из scikit-learn. Положительный класс — исходная метка 0."}[source])
            x, y, categories = example(source)
            signature = source
            with st.expander("Результаты десяти запусков на трёх датасетах"):
                results = pd.read_csv(Path(__file__).parent / "results/comparison/summary.csv")
                st.dataframe(results.pivot(index="Модель", columns="source", values="auc_mean").round(4))
                st.caption("Средний ROC-AUC на валидации. Модели обучались заново на каждом датасете при seed 42–51. Ниже запускается отдельное сравнение с seed 42.")
        split = split_rows(x, y)
    except (OSError, ValueError) as error:
        st.session_state.pop("comparison_report", None)
        st.warning(str(error) if private and isinstance(error, TableError) else "Проверьте локальный набор и формат данных.")
        return
    if private:
        st.caption("Стратифицированные части до удаления выбросов на train")
    st.dataframe(split.summary(y), hide_index=True, width="stretch")
    st.write("**Random Forest** · 100 деревьев. Для всех моделей используются одни и те же строки и перестановка исходных столбцов.")
    extra = st.multiselect("С чем сравнить лес", MODELS[1:], default=MODELS[1:], key="other_models")
    names = (RF, *extra)
    with st.expander("Как модели принимают решение"):
        st.write("Дерево ищет порог, который лучше разделяет классы, и повторяет шаг на ветвях. Лес усредняет вероятности ста деревьев, обученных на разных выборках и подмножествах признаков.")
        st.write("Логистическая регрессия определяет веса стандартизованных признаков. Бустинг строит деревья последовательно, исправляя ошибки предыдущих. Базовый прогноз равен доле класса 1 на train.")
    signature = (signature, names)
    saved = st.session_state.get("comparison_report", {})
    if saved.get("signature") != signature:
        st.session_state.pop("comparison_report", None)
        saved = {}
    if st.button("Обучить и сравнить" if extra else "Обучить Random Forest", type="primary", width="stretch", key="fit_csv"):
        st.session_state.pop("comparison_report", None)
        try:
            with st.spinner("Обучаем на train и измеряем важности на валидации…"):
                scores, ranks = compare(x, y, categories, names, private=private, factor=factor)
        except (ValueError, TypeError, ArithmeticError):
            st.error("Не удалось обучить модели. Проверьте столбцы и диапазоны значений.")
            return
        saved = dict(signature=signature, scores=scores, ranks=ranks)
        st.session_state.comparison_report = saved
    if not saved:
        return
    with st.container(key="model_results"):
        report_view(saved["scores"], saved["ranks"])
    st.subheader("Отложенный тест")
    if "final" not in saved:
        model = st.selectbox("Выберите модель по валидации", names)
        st.caption("Сначала фиксируем выбор. Затем заново обучаем модель на train + validation. Повторный выбор по тестовой оценке исказит результат.")
        if st.button("Проверить выбранную модель", key="test_csv"):
            try:
                saved["final"] = final_score(x, y, categories, model, private=private, factor=factor)
            except (ValueError, TypeError, ArithmeticError):
                st.error("Итоговая проверка не завершена. Проверьте входные данные.")
    if "final" in saved:
        final = saved["final"]
        st.success(f"{final['Модель']} · fit на {final['Обучение']} · тест на {len(split.test)} · ROC-AUC {final['ROC_AUC']:.4f}")
        st.dataframe(pd.DataFrame([final]).round(4), hide_index=True)
