"""Local read-only dashboard for submitted feedback."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(page_title="Отзывы · Cardio Feature Lab", layout="wide")
st.title("Отзывы · Cardio Feature Lab")

st.caption("Таблица обновляется каждые 5 секунд, пока страница открыта.")


@st.fragment(run_every="5s")
def render_reviews() -> None:
    db_path = Path(os.environ["FEEDBACK_DB_PATH"])
    if not db_path.is_file():
        st.info("Пока никто не отправил отзыв.")
        return

    try:
        with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as connection:
            reviews = pd.read_sql_query("""
                SELECT id AS "№", submitted_at AS "Дата (UTC)",
                       ease AS "Удобство (1–5)", charts AS "Понятность графиков (1–5)",
                       controls AS "Работа параметров", export AS "Совпадение CSV",
                       comment AS "Что улучшить"
                FROM reviews
                ORDER BY id DESC
            """, connection)
    except (sqlite3.Error, pd.errors.DatabaseError):
        st.error("Не удалось прочитать базу отзывов.")
        return

    if reviews.empty:
        st.info("Пока никто не отправил отзыв.")
        return

    st.caption(f"Всего отзывов: {len(reviews)}")
    st.dataframe(reviews, hide_index=True, width="stretch")

    csv_reviews = reviews.copy()
    csv_reviews["Что улучшить"] = csv_reviews["Что улучшить"].map(
        lambda value: "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value
    )
    st.download_button(
        "Скачать отзывы CSV",
        csv_reviews.to_csv(index=False).encode("utf-8-sig"),
        file_name="cardio-reviews.csv",
        mime="text/csv",
        on_click="ignore",
    )


render_reviews()
