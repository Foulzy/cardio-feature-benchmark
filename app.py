"""Streamlit dashboard for comparing feature-importance rankings."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from benchmark_ui import BenchmarkView, demo_result, normalize_result


st.set_page_config(page_title="Cardio Feature Lab", page_icon="♡", layout="wide")


def load_runner() -> tuple[Callable[[Mapping[str, Any]], Mapping[str, Any]], bool]:
    """Use the team benchmark API when present, otherwise the labelled demo."""
    try:
        from cardio_benchmark.benchmark import BenchmarkConfig, run_benchmark
    except ModuleNotFoundError as error:
        if error.name not in {"cardio_benchmark", "cardio_benchmark.benchmark"}:
            raise
        if (Path(__file__).parent / "src/cardio_benchmark/benchmark.py").is_file():
            raise ImportError("Установите зависимости командой python -m pip install -r requirements.txt.") from error
        return lambda config: {**demo_result(), "config": dict(config)}, True

    def run(config: Mapping[str, Any]) -> Mapping[str, Any]:
        result = run_benchmark(
            BenchmarkConfig(
                seed=config["seed"],
                test_size=config["test_size"],
                n_repeats=config["n_repeats"],
            )
        )
        return {
            "roc_auc": result.roc_auc,
            "spearman": result.spearman,
            "rankings": result.rankings.to_dict(orient="records"),
            "config": asdict(result.config),
        }

    return run, False


def rankings_frame(view: BenchmarkView) -> pd.DataFrame:
    long = pd.DataFrame([row.__dict__ for row in view.rankings])
    rank = long.pivot(index="feature", columns="method", values="rank")
    importance = long.pivot(index="feature", columns="method", values="importance")
    table = pd.DataFrame(
        {
            "Признак": rank.index,
            "Ранг MDI": rank["mdi"].values,
            "Ранг Permutation": rank["permutation"].values,
            "Ранг MDI-OOB": rank["mdi_oob"].values,
            "Разница рангов": (rank["mdi"] - rank["permutation"]).abs().values,
            "Важность MDI": importance["mdi"].values,
            "Важность Permutation": importance["permutation"].values,
            "Важность MDI-OOB": importance["mdi_oob"].values,
        }
    )
    return table.sort_values(["Ранг MDI", "Признак"]).reset_index(drop=True)


def rank_chart(table: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    colors = {"Ранг MDI": "#356AE6", "Ранг Permutation": "#25A18E", "Ранг MDI-OOB": "#E09B35"}
    for column in ("Ранг MDI", "Ранг Permutation", "Ранг MDI-OOB"):
        figure.add_trace(
            go.Scatter(
                x=table[column],
                y=table["Признак"],
                mode="lines+markers",
                name=column.replace("Ранг ", ""),
                line={"color": colors[column], "width": 3, "shape": "spline"},
                marker={"size": 10, "line": {"color": "white", "width": 2}},
            )
        )
    max_rank = float(table[["Ранг MDI", "Ранг Permutation", "Ранг MDI-OOB"]].max().max())
    figure.update_layout(
        height=max(330, 54 * len(table)),
        margin={"l": 10, "r": 20, "t": 35, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F7FAFF",
        legend={"orientation": "h", "y": 1.12, "x": 0},
        xaxis={"title": "Ранг", "range": [max_rank + 0.35, 0.65], "dtick": 1, "gridcolor": "#E2EAF5"},
        yaxis={"title": "", "gridcolor": "#EEF3F9"},
        hovermode="y unified",
    )
    return figure


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        :root { --ink:#15213a; --muted:#60708f; --line:#dce6f3; --blue:#356ae6; }
        html, body, .stApp, [data-testid="stAppViewContainer"] { color-scheme: light !important; color:var(--ink) !important; }
        .stApp, [data-testid="stAppViewContainer"] { background: linear-gradient(145deg,#f7fbff 0%,#ffffff 48%,#f3f8ff 100%) !important; }
        [data-testid="stSidebar"], [data-testid="stSidebarContent"] { background:#fff !important; color:var(--ink) !important; }
        .block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 4rem; }
        h1,h2,h3,p,label,span,div,[data-testid="stMarkdownContainer"],
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"],
        [data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"] { color:var(--ink); }
        [data-testid="stMetric"], .soft-card { background:rgba(255,255,255,.92); border:1px solid var(--line); border-radius:22px; padding:1.15rem 1.25rem; box-shadow:0 12px 35px rgba(56,94,142,.08); }
        [data-testid="stMetricLabel"], [data-testid="stCaptionContainer"], .stCaption { color:var(--muted) !important; }
        .eyebrow { color:var(--blue); font-weight:700; letter-spacing:.08em; text-transform:uppercase; font-size:.78rem; }
        .hero { border:1px solid var(--line); border-radius:30px; padding:2rem 2.2rem; background:radial-gradient(circle at 85% 20%,#e0edff 0,transparent 35%),rgba(255,255,255,.94); box-shadow:0 22px 55px rgba(62,95,140,.1); margin-bottom:1.5rem; }
        .hero h1 { font-size:clamp(2rem,4vw,3.55rem); letter-spacing:-.045em; margin:.4rem 0 .65rem; line-height:1.02; }
        .hero p { color:var(--muted); max-width:760px; font-size:1.05rem; }
        .mode-pill { display:inline-block; padding:.45rem .8rem; border-radius:999px; background:#fff4d8; color:#8a5c00; font-weight:650; font-size:.82rem; }
        .stButton > button { border-radius:14px; border:0; background:var(--blue) !important; color:white !important; font-weight:700; padding:.72rem 1.2rem; box-shadow:0 10px 24px rgba(53,106,230,.22); }
        .stButton > button * { color:white !important; }
        .stButton > button:hover { background:#2859ca !important; color:white !important; }
        [data-testid="stDownloadButton"] button { border-radius:14px; border:1px solid var(--line); background:white !important; color:var(--ink) !important; }
        [data-testid="stDownloadButton"] button * { color:var(--ink) !important; }
        [data-testid="stNumberInput"] input { background:#fff !important; color:var(--ink) !important; -webkit-text-fill-color:var(--ink) !important; }
        [data-testid="stAlert"] { background:#eef5ff !important; }
        [data-testid="stAlert"] * { color:var(--ink) !important; }
        [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:18px; overflow:hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    apply_styles()
    st.markdown(
        """<section class="hero"><div class="eyebrow">Cardio Feature Lab</div>
        <h1>Сравнение важности<br>признаков сердца</h1>
        <p>Один прогон Random Forest, два независимых метода оценки и понятное сравнение рангов для исследователя.</p></section>""",
        unsafe_allow_html=True,
    )

    try:
        runner, is_demo = load_runner()
    except ImportError as error:
        st.error(f"Не удалось подключить модуль сравнения: {error}")
        return

    with st.sidebar:
        st.subheader("Источник данных")
        if is_demo:
            st.info("Встроенный учебный пример: 3 признака")
            st.caption("Загружать файл не нужно. После подключения командного API здесь автоматически будет использоваться Cleveland.")
        else:
            st.success("Cleveland · командный API подключён")
            st.caption("Датасет загружает run_benchmark по единому протоколу команды.")
        st.divider()
        st.header("Параметры запуска")
        seed = st.number_input("Seed", min_value=0, value=42, step=1)
        test_size = st.slider("Отложенная доля", 0.1, 0.4, 0.2, 0.05)
        repeats = st.slider("Число перестановок", 5, 30, 10)
        st.caption("Метрика модели: ROC‑AUC")
        run_clicked = st.button("Запустить сравнение", type="primary", width="stretch")

    if is_demo:
        st.markdown('<span class="mode-pill">Учебный пример · 3 признака</span>', unsafe_allow_html=True)

    if run_clicked:
        config = {"seed": int(seed), "test_size": float(test_size), "n_repeats": int(repeats), "metric": "roc_auc"}
        try:
            with st.spinner("Обучаем модель и сравниваем методы…"):
                view = normalize_result(runner(config))
                st.session_state["benchmark_view"] = view
                st.session_state["benchmark_config"] = dict(view.config or config)
                st.session_state["run_count"] = st.session_state.get("run_count", 0) + 1
                st.session_state["just_completed"] = True
        except Exception as error:  # UI boundary: turn API failures into a useful message.
            st.error(f"Не удалось выполнить сравнение: {error}")

    view: BenchmarkView | None = st.session_state.get("benchmark_view")
    if view is None:
        if not run_clicked:
            source = "Учебный пример готов." if is_demo else "Для сравнения будет использован Cleveland."
            st.info(f"{source} Настройте параметры слева и нажмите «Запустить сравнение».")
        return

    if st.session_state.pop("just_completed", False):
        st.success(f"Сравнение завершено. Результат запуска #{st.session_state.get('run_count', 1)} сохранён и готов к скачиванию.")

    table = rankings_frame(view)
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("ROC‑AUC модели", f"{view.roc_auc:.3f}")
    metric_b.metric("Спирмен", "Не определён" if view.spearman is None else f"{view.spearman:.3f}")
    metric_c.metric("Признаков", str(len(table)))
    if view.spearman is None:
        st.caption("Спирмен не определён: один из наборов рангов не меняется или содержит только одинаковые значения.")

    st.subheader("Ранги методов")
    st.caption("Ранг 1 — самый высокий. Для чтения исходный длинный rankings преобразован в широкую таблицу; CSV сохраняется в исходном формате.")
    st.dataframe(
        table.style.format({
            "Ранг MDI": "{:.2f}", "Ранг Permutation": "{:.2f}", "Разница рангов": "{:.2f}",
            "Важность MDI": "{:.4f}", "Важность Permutation": "{:.4f}",
        }),
        width="stretch",
        hide_index=True,
    )

    chart_col, download_col = st.columns([2.2, 1])
    with chart_col:
        st.subheader("Как расходятся ранги")
        st.plotly_chart(rank_chart(table), config={"displayModeBar": False})
    with download_col:
        st.subheader("Результат запуска")
        config = st.session_state.get("benchmark_config", {})
        st.write(f"Запуск: **#{st.session_state.get('run_count', 1)}**")
        st.write(f"Seed: **{config.get('seed', 42)}**")
        st.write(f"Отложенная доля: **{config.get('test_size', 0.2):.2f}**")
        st.write(f"Перестановок: **{config.get('n_repeats', 10)}**")
        rankings = pd.DataFrame([row.__dict__ for row in view.rankings])
        csv = rankings[["method", "feature", "importance", "rank"]].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Скачать CSV", csv, "feature_rankings.csv", "text/csv",
            width="stretch", on_click="ignore",
        )
        st.caption("Скачивание использует сохранённый результат и не запускает обучение повторно.")


if __name__ == "__main__":
    main()
