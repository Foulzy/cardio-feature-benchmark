"""ML1 teaching panel for the fixed, public Cleveland protocol."""
from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split


def show_protocol():
    from cardio_benchmark.comparison import example
    folder = Path(__file__).parent / "results/ml1-final"
    st.title("Как проходит обучение")
    st.caption("ML1  /  Cleveland  /  303 строки  ·  13 признаков  ·  seed 42")
    st.write("Модель учится различать две метки в таблице UCI. Наша задача — проверить, какие столбцы помогают ей это делать и насколько устойчив их порядок.")
    for col, label, n, detail in zip(st.columns(3), ["Обучение", "Валидация", "Тест"],
                                    [181, 61, 61], ["98 + 83", "33 + 28", "33 + 28"]):
        with col.container(border=True):
            st.metric(label, str(n))
            st.caption("Классы 0 и 1 · " + detail)
    st.markdown("**1.** Откладываем тест. Внутри 242 строк выделяем 61 для валидации. На 181 строке определяем медианы, моды, категории и обучаем 100 деревьев.")
    st.markdown("**2.** Оцениваем лес на валидации. Фиксируем настройки и заново обучаем весь пайплайн на 242 строках. Оцениваем его на 61 тестовой строке.")
    st.info("ROC-AUC на валидации 0,897  ·  на тесте после повторного fit 0,934. Выборки и обученные модели различаются.")
    with st.expander("Показать номера строк каждой выборки"):
        try:
            x, y, _ = example("Cleveland")
        except (OSError, ValueError):
            st.warning("Нужен локальный Cleveland.")
        else:
            pool, test = train_test_split(x.index, stratify=y, test_size=.2, random_state=42)
            train, valid = train_test_split(pool, stratify=y.loc[pool], test_size=.25, random_state=42)
            st.caption("Нумерация с 1 в исходном файле Cleveland без заголовка.")
            parts = pd.Series(index=x.index + 1, dtype="object", name="split")
            for title, idx in [("train", train), ("validation", valid), ("test", test)]:
                st.text(title + " · " + ", ".join(map(str, sorted(idx + 1))))
                parts.loc[idx + 1] = title
            st.download_button("Скачать номера строк", parts.to_csv(index_label="row"), "cleveland_splits.csv")
    st.subheader("Сравнение пяти методов")
    st.caption("Отдельная серия ML1 × ML4  ·  242 train / 61 test  ·  seed 42–51  ·  коммит f287a3b")
    scores = pd.read_csv(folder / "model_scores.csv").set_index("seed")
    st.metric("Средний ROC-AUC по 10 запускам", f"{scores.roc_auc.mean():.4f}")
    st.line_chart(scores, y="roc_auc", color="#315ce0", height=215)
    st.markdown("**Устойчивость** показывает, насколько сохраняются места признаков при изменении seed. **Согласие** показывает, насколько похожи оценки разных методов в одном запуске.")
    stable = pd.read_csv(folder / "rank_stability.csv")
    stats = stable.groupby("method").spearman.agg(["median","min","max"]).sort_values("median",ascending=False)
    stats.columns = ["Медиана", "Минимум", "Максимум"]
    st.dataframe(stats.round(3), width="stretch")
    st.caption("Частые одинаковые ранги у Boruta ограничивают интерпретацию. Разбиения пересекаются. Клиническая пригодность не установлена.")
