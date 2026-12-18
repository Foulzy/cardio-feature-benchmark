"""Streamlit dashboard for comparing feature-importance rankings."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict
from html import escape
from pathlib import Path
from typing import Any
from urllib.request import urlopen
import hashlib
import ssl
import certifi

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from benchmark_ui import BenchmarkView, demo_result, normalize_result


st.set_page_config(page_title="Cardio Feature Lab", page_icon="♡", layout="wide")



def cleveland_path() -> Path:
    """Keep a verified copy for local runs and hosted Streamlit."""
    from cardio_benchmark.data import CLEVELAND_URL, DEFAULT_DATA_PATH

    path = Path(DEFAULT_DATA_PATH)
    if path.is_file():
        return path
    with urlopen(CLEVELAND_URL, timeout=30, context=ssl.create_default_context(cafile=certifi.where())) as response:
        content = response.read()
    digest = hashlib.sha256(content).hexdigest()
    if digest != "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8":
        raise ValueError("Контрольная сумма датасета Cleveland не совпала.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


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
                data_path=cleveland_path(),
                seed=config["seed"],
                test_size=config["test_size"],
                n_repeats=config["n_repeats"],
                include_shap=config.get("include_shap", False),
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
    if "shap" in rank.columns:
        table["Ранг SHAP"] = rank["shap"].values
        table["Важность SHAP"] = importance["shap"].values
    return table.sort_values(["Ранг MDI", "Признак"]).reset_index(drop=True)


def rank_chart(table: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    colors = {"Ранг MDI": "#356AE6", "Ранг Permutation": "#25A18E", "Ранг MDI-OOB": "#E09B35", "Ранг SHAP": "#9954C8"}
    rank_columns = [column for column in colors if column in table]
    for column in rank_columns:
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
    max_rank = float(table[rank_columns].max().max())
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


def clinical_charts(features: pd.DataFrame, target: pd.Series, selected: str) -> tuple[go.Figure, go.Figure]:
    """Plot a numeric feature and its within-class correlations."""
    from cardio_benchmark.data import NUMERIC_FEATURES

    box = go.Figure()
    bars = go.Figure()
    for label in (0, 1):
        group = features.loc[target == label]
        name = f"Класс {label}"
        box.add_trace(go.Box(y=group[selected].dropna(), name=name, boxpoints="outliers"))
        correlations = group[list(NUMERIC_FEATURES)].corr(method="spearman")[selected].drop(index=selected).dropna()
        bars.add_trace(go.Bar(name=name, x=correlations.index, y=correlations.values))
    box.update_layout(title=f"Распределение {selected} по классам", yaxis_title=selected)
    bars.update_layout(title=f"Корреляции с {selected} внутри классов", barmode="group", yaxis_title="Спирмен", yaxis_range=[-1, 1])
    return box, bars


def feature_importance_chart(view: BenchmarkView, selected: str) -> go.Figure:
    rows = [row for row in view.rankings if row.feature == selected]
    figure = go.Figure(go.Bar(
        x=[row.method.upper().replace("PERMUTATION", "Permutation") for row in rows],
        y=[row.importance for row in rows],
        marker_color=["#3267df", "#1c9a83", "#e39a34", "#8c58c5"][:len(rows)],
        customdata=[row.rank for row in rows],
        hovertemplate="Важность: %{y:.4f}<br>Ранг: %{customdata:.2f}<extra></extra>",
    ))
    figure.update_layout(title=f"Важность {selected} по методам", yaxis_title="Важность", margin=dict(l=12, r=12, t=55, b=24), height=350)
    return figure


def feature_data_charts(features: pd.DataFrame, target: pd.Series, selected: str) -> tuple[go.Figure, go.Figure]:
    """Show valid class slices for numeric and categorical source features."""
    from cardio_benchmark.data import NUMERIC_FEATURES

    if selected in NUMERIC_FEATURES:
        return clinical_charts(features, target, selected)

    counts = pd.crosstab(features[selected].astype("string").fillna("Пропуск"), target, normalize="columns")
    distribution = go.Figure()
    for label, color in ((0, "#3267df"), (1, "#e39a34")):
        if label in counts:
            distribution.add_trace(go.Bar(name=f"Класс {label}", x=counts.index, y=counts[label], marker_color=color))
    distribution.update_layout(title=f"Доли значений {selected} по классам", barmode="group", yaxis_title="Доля внутри класса", height=350)

    rates = pd.crosstab(features[selected].astype("string").fillna("Пропуск"), target, normalize="index")
    class_one = rates[1] if 1 in rates else pd.Series(0, index=rates.index)
    associations = go.Figure(go.Bar(x=class_one.index, y=class_one.values, marker_color="#1c9a83"))
    associations.update_layout(title=f"Доля класса 1 для значений {selected}", yaxis_title="Доля класса 1", yaxis_range=[0, 1], height=350)
    return distribution, associations


def patient_space_chart(features: pd.DataFrame, target: pd.Series) -> go.Figure:
    """Three raw numeric measurements, coloured by observed class."""
    plot = features[["age", "thalach", "oldpeak"]].copy()
    plot["Класс"] = target.map({0: "Класс 0", 1: "Класс 1"}).values
    figure = px.scatter_3d(plot, x="age", y="thalach", z="oldpeak", color="Класс",
                           color_discrete_map={"Класс 0": "#3267df", "Класс 1": "#e39a34"},
                           opacity=.72, labels={"age": "Возраст", "thalach": "Макс. пульс", "oldpeak": "ST депрессия"})
    figure.update_traces(marker={"size": 4})
    figure.update_layout(height=490, margin=dict(l=0, r=0, t=20, b=0),
                         scene=dict(bgcolor="#f7faff"), legend=dict(orientation="h", y=1.04))
    return figure


def run_insight(table: pd.DataFrame) -> str:
    rank_columns = [column for column in table if column.startswith("Ранг ")]
    consensus = table.assign(mean_rank=table[rank_columns].mean(axis=1)).sort_values("mean_rank").iloc[0]
    spread = table.assign(rank_spread=table[rank_columns].max(axis=1) - table[rank_columns].min(axis=1)).sort_values("rank_spread", ascending=False).iloc[0]
    return (f"В этом прогоне **{consensus['Признак']}** имеет лучший средний ранг по методам "
            f"({consensus['mean_rank']:.1f}). Сильнее всего методы расходятся для **{spread['Признак']}** "
            f"(разброс рангов {spread['rank_spread']:.1f}). Это описание текущего расчёта, а не клиническая рекомендация.")


def agreement_chart(table: pd.DataFrame) -> go.Figure:
    columns = [column for column in table if column.startswith("Ранг ")]
    agreement = table[columns].corr(method="spearman")
    names = [column.removeprefix("Ранг ") for column in columns]
    figure = go.Figure(go.Heatmap(z=agreement.values, x=names, y=names, zmin=-1, zmax=1,
                                  colorscale="RdBu", reversescale=True, text=agreement.round(2).values,
                                  texttemplate="%{text}", hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>"))
    figure.update_layout(height=360, margin=dict(l=12, r=12, t=25, b=24))
    return figure


def render_feedback() -> None:
    st.subheader("Обратная связь")
    st.caption("Пять коротких вопросов об удобстве и корректности работы сайта. Не указывайте личные медицинские данные.")
    with st.form("feedback_form", clear_on_submit=False):
        ease = st.slider("1. Насколько удобно пользоваться сайтом?", 1, 5, 3)
        charts = st.slider("2. Насколько понятны графики?", 1, 5, 3)
        controls = st.radio("3. Корректно ли работают параметры запуска?", ["Да", "Частично", "Нет", "Не проверял(а)"], index=3, horizontal=True)
        export = st.radio("4. Совпадает ли CSV с результатом на экране?", ["Да", "Нет", "Не проверял(а)"], index=2, horizontal=True)
        comment = st.text_area("5. Что стоит улучшить?", max_chars=500)
        submitted = st.form_submit_button("Сохранить отзыв")
    if submitted:
        st.session_state["feedback_draft"] = {"ease": ease, "charts": charts, "controls": controls, "export": export, "comment": comment}
    if "feedback_draft" in st.session_state:
        st.success("Отзыв сохранён в этой сессии. Пока не подключено общее хранилище, его можно скачать и передать команде.")
        feedback_csv = pd.DataFrame([st.session_state["feedback_draft"]]).to_csv(index=False).encode("utf-8-sig")
        st.download_button("Скачать отзыв CSV", feedback_csv, "feedback.csv", "text/csv", on_click="ignore")


def render_footer() -> None:
    st.markdown("<footer class='section-intro'>Cardio Feature Lab · Данные Cleveland (UCI). Результаты помогают сравнить методы и не являются медицинским заключением.</footer>", unsafe_allow_html=True)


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
        [data-testid="stAppViewContainer"] { position:relative; isolation:isolate; }
        [data-testid="stAppViewContainer"]::before { content:""; position:fixed; width:38rem; height:38rem; right:-13rem; top:5rem; border-radius:50%; pointer-events:none; z-index:-1; background:radial-gradient(circle,#d8e9ff 0%,rgba(216,233,255,0) 68%); animation:float-bg 15s ease-in-out infinite alternate; }
        .hero { position:relative; overflow:hidden; }
        .hero::after { content:""; position:absolute; width:17rem; height:17rem; right:-4rem; top:-7rem; border:1px solid #b9d1f6; border-radius:48% 52% 63% 37%; transform:rotate(18deg); pointer-events:none; animation:float-bg 12s ease-in-out infinite alternate; }
        .hero h1,.hero p,.hero .eyebrow { position:relative; z-index:1; }
        .stButton > button, [data-testid="stDownloadButton"] button { transition:transform .18s ease, box-shadow .18s ease, background .18s ease; }
        .stButton > button:hover, [data-testid="stDownloadButton"] button:hover { transform:translateY(-2px); box-shadow:0 15px 26px rgba(53,106,230,.18); }
        .section-intro { color:var(--muted); font-size:.98rem; line-height:1.55; }
        .feature-card { background:#fff; border:1px solid var(--line); border-radius:18px; padding:1rem 1.15rem; margin:.5rem 0; box-shadow:0 8px 24px rgba(56,94,142,.07); }
        .feature-card strong { display:block; font-size:1.12rem; margin-bottom:.3rem; }
        .feature-card span { color:var(--muted); font-size:.9rem; }
        .video-card { border:1px dashed #9ab8e7; border-radius:22px; background:#f7fbff; padding:1.3rem; color:var(--muted); }
        .st-key-mobile_rank_cards { display:none; }
        @keyframes float-bg { from { transform:translate3d(0,0,0) rotate(0deg); } to { transform:translate3d(-2rem,2rem,0) rotate(13deg); } }
        @media (max-width: 760px) {
          .block-container { padding:1rem .75rem 3rem; }
          [data-testid="stHorizontalBlock"] { flex-wrap:wrap !important; }
          [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width:100% !important; flex:1 1 100% !important; }
          div[role="radiogroup"] { flex-wrap:wrap; }
          .hero { padding:1.35rem 1.15rem; border-radius:22px; margin-bottom:1rem; }
          .hero h1 { font-size:clamp(1.95rem,9vw,2.7rem); line-height:1.08; }
          .hero p { font-size:.94rem; }
          [data-testid="stMetric"] { padding:.85rem !important; border-radius:16px; }
          .st-key-desktop_rank_table { display:none; }
          .st-key-mobile_rank_cards { display:block; }
          [data-testid="stPlotlyChart"] { min-width:0; }
          .stButton > button, [data-testid="stDownloadButton"] button { width:100%; min-height:46px; }
        }
        @media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation-duration:.01ms !important; transition-duration:.01ms !important; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    apply_styles()
    st.markdown(
        """<section class="hero"><div class="eyebrow">Cardio Feature Lab</div>
        <h1>Сравнение важности<br>признаков сердца</h1>
        <p>Единый бенчмарк помогает исследователю сравнить важность 13 признаков сердца, увидеть расхождение методов и скачать воспроизводимый результат.</p></section>""",
        unsafe_allow_html=True,
    )

    video_path = Path(__file__).parent / "assets/demo_walkthrough.mp4"
    if video_path.is_file():
        st.subheader("Как пользоваться сайтом")
        st.video(video_path)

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
        include_shap = st.checkbox("Добавить SHAP", value=False, disabled=is_demo)
        st.caption("Метрика модели: ROC‑AUC")
        run_clicked = st.button("Запустить сравнение", type="primary", width="stretch")

    if is_demo:
        st.markdown('<span class="mode-pill">Учебный пример · 3 признака</span>', unsafe_allow_html=True)

    if run_clicked:
        config = {"seed": int(seed), "test_size": float(test_size), "n_repeats": int(repeats), "metric": "roc_auc", "include_shap": include_shap}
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
        render_feedback()
        render_footer()
        return

    if st.session_state.pop("just_completed", False):
        st.success(f"Сравнение завершено. Результат запуска #{st.session_state.get('run_count', 1)} сохранён и готов к скачиванию.")

    table = rankings_frame(view)
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("ROC‑AUC модели", f"{view.roc_auc:.3f}")
    metric_b.metric("Спирмен MDI / Permutation", "Не определён" if view.spearman is None else f"{view.spearman:.3f}")
    metric_c.metric("Признаков", str(len(table)))
    if view.spearman is None:
        st.caption("Спирмен не определён: один из наборов рангов не меняется или содержит только одинаковые значения.")

    st.info(run_insight(table))
    st.subheader("Обзор рангов")
    st.caption("Нажмите на точку признака на графике: ниже откроются три среза. Ранг 1 — самый высокий. Значения и CSV относятся к одному сохранённому прогону.")
    chart_col, table_col = st.columns([1.25, 1], gap="large")
    with chart_col:
        event = st.plotly_chart(rank_chart(table), key="rank_overview", on_select="rerun", selection_mode="points", config={"displayModeBar": False}, width="stretch")
    points = event.selection.points if event else []
    clicked = points[0].get("y") if points else None
    with table_col:
        st.subheader("Таблица сравнения")
        compact_columns = ["Признак"] + [column for column in table if column.startswith("Ранг ")] + ["Разница рангов"]
        with st.container(key="desktop_rank_table"):
            st.dataframe(table[compact_columns].style.format({column: "{:.2f}" for column in compact_columns if column != "Признак"}),
                         width="stretch", height=640, hide_index=True)
        with st.container(key="mobile_rank_cards"):
            for _, row in table.iterrows():
                ranks = " · ".join(f"{column.removeprefix('Ранг ')} {row[column]:.1f}" for column in compact_columns if column.startswith("Ранг "))
                st.markdown(f"<div class='feature-card'><strong>{escape(str(row['Признак']))}</strong><span>{escape(ranks)}<br>Разница: {row['Разница рангов']:.1f}</span></div>", unsafe_allow_html=True)
        with st.expander("Показать значения важности"):
            importance_columns = ["Признак"] + [column for column in table if column.startswith("Важность ")]
            st.dataframe(table[importance_columns].style.format({column: "{:.4f}" for column in importance_columns if column != "Признак"}), width="stretch", hide_index=True)

    with st.expander("Сетка согласованности методов"):
        st.caption("Коэффициенты Спирмена между полными рейтингами текущего прогона. При новом запуске с другими параметрами сетка пересчитывается.")
        st.plotly_chart(agreement_chart(table), width="stretch", config={"displayModeBar": False})

    st.subheader("Срез по выбранному признаку")
    feature_names = table["Признак"].tolist()
    if clicked in feature_names and clicked != st.session_state.get("last_chart_click"):
        st.session_state["detail_feature"] = clicked
        st.session_state["last_chart_click"] = clicked
    elif not clicked:
        st.session_state.pop("last_chart_click", None)
    elif st.session_state.get("detail_feature") not in feature_names:
        st.session_state["detail_feature"] = feature_names[0]
    selected = st.selectbox("Выберите признак или нажмите точку на графике", feature_names, key="detail_feature")
    st.caption("Первый график показывает оценки методов. Следующие два описывают исходные данные внутри классов; они не означают причинную связь.")
    st.plotly_chart(feature_importance_chart(view, selected), width="stretch", config={"displayModeBar": False})

    try:
        from cardio_benchmark.data import NUMERIC_FEATURES, load_cleveland
        features, target = load_cleveland(cleveland_path())
    except (ImportError, OSError, ValueError) as error:
        st.info(f"Графики исходных данных недоступны: {error}")
    else:
        distribution, association = feature_data_charts(features, target, selected)
        left, right = st.columns(2)
        with left:
            st.plotly_chart(distribution, width="stretch", config={"displayModeBar": False})
            st.caption("Распределение признака отдельно для каждого класса.")
        with right:
            st.plotly_chart(association, width="stretch", config={"displayModeBar": False})
            st.caption("Для числового признака — корреляции Спирмена; для категориального — доля класса 1 по значениям.")
        st.subheader("3D обзор исходных данных")
        st.caption("Поверните график мышью или пальцем. Оси показывают возраст, максимальный пульс и ST депрессию; цвет — наблюдаемый класс. 3D обзор дополняет точные ранги выше.")
        st.plotly_chart(patient_space_chart(features, target), width="stretch", config={"displayModeBar": False})

    st.subheader("Результат запуска")
    config = st.session_state.get("benchmark_config", {})
    st.caption(f"Запуск #{st.session_state.get('run_count', 1)} · seed {config.get('seed', 42)} · отложенная доля {config.get('test_size', 0.2):.2f} · перестановок {config.get('n_repeats', 10)}")
    rankings = pd.DataFrame([row.__dict__ for row in view.rankings])
    csv = rankings[["method", "feature", "importance", "rank"]].to_csv(index=False).encode("utf-8-sig")
    st.download_button("Скачать CSV", csv, "feature_rankings.csv", "text/csv", width="stretch", on_click="ignore")
    st.caption("Скачивание использует сохранённый результат и не запускает обучение повторно.")
    render_feedback()
    render_footer()


if __name__ == "__main__":
    main()
