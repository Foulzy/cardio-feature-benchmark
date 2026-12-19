"""Streamlit dashboard for comparing feature-importance rankings."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any
from urllib.request import urlopen
from urllib.parse import quote

from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import AuthorizedSession
from google.oauth2.service_account import Credentials
from requests.exceptions import RequestException
import hashlib
import ssl
import certifi

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from benchmark_ui import BenchmarkView, demo_result, normalize_result


st.set_page_config(page_title="Cardio Feature Lab", page_icon="♡", layout="wide")



def cleveland_path() -> Path:
    """Keep a verified copy for local runs and hosted Streamlit."""
    from cardio_benchmark.data import CLEVELAND_URL, DEFAULT_DATA_PATH, CLEVELAND_SHA

    path = Path(DEFAULT_DATA_PATH)
    if path.is_file():
        if path.stat().st_size > 100_000 or hashlib.sha256(path.read_bytes()).hexdigest() != CLEVELAND_SHA:
            raise ValueError("Контрольная сумма Cleveland не совпала.")
        return path
    with urlopen(CLEVELAND_URL, timeout=30, context=ssl.create_default_context(cafile=certifi.where())) as response:
        content = response.read(100_001)
    digest = hashlib.sha256(content).hexdigest()
    if digest != CLEVELAND_SHA:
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
                include_boruta=config.get("include_boruta", False),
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
    if "boruta" in rank.columns:
        table["Ранг Boruta"] = rank["boruta"].values
        table["Важность Boruta"] = importance["boruta"].values
    return table.sort_values(["Ранг MDI", "Признак"]).reset_index(drop=True)


rank_scene = st.components.v2.component(
    "rank_scene",
    html="""<div class="scene"><div class="legend"></div><svg aria-label="Ранги по признакам и методам"></svg>
    <div class="row"><output aria-live="polite">Выберите точку</output></div></div>""",
    css=""".scene{background:linear-gradient(145deg,#fff,#f1f7ff);border:1px solid #dce6f3;border-radius:22px;padding:14px;color:#213553;font:14px system-ui}
    .legend,.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:12px;font-weight:600}
    output{font-size:14px;line-height:1.5}
    output ul{margin:.25rem 0 0;padding-inline-start:1.25rem;font-weight:400}
    svg{width:100%;display:block;user-select:none}circle{cursor:pointer}
    button{border:1px solid #ceddf5;border-radius:12px;background:white;color:#315ce0;padding:8px}""",
    js=Path(__file__).with_name("ranks.js").read_text(encoding="utf-8"),
)


def rank_background() -> str:
    return (
        '<div class="rank-bg" aria-hidden="true">'
        '<span></span><span></span><span></span></div>'
    )


def render_fixed_chart(figure, key):
    if st.session_state.get("night"):
        axis = dict(backgroundcolor="#162a45", gridcolor="#395270", color="#deecff")
        figure.update_layout(paper_bgcolor="#101f35", font_color="#eaf3ff",
                             scene=dict(xaxis=axis, yaxis=axis, zaxis=axis))
        colors = {"#315ce0": "#78aaff", "#00857c": "#49dacc",
                  "#ce721d": "#ffb360", "#9251be": "#cf98ff"}
        for trace in figure.data:
            style = trace.line if trace.mode == "lines" else trace.marker
            style.color = colors.get(style.color, style.color)
    st.plotly_chart(figure, key=key, theme=None, width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False})


def scene(title, x, y, z, limits=None):
    axis = dict(backgroundcolor="#f4f8ff", gridcolor="#d6e1ef", showbackground=True,
                tickfont=dict(size=11), title_font=dict(size=12))
    fig = go.Figure()
    fig.update_layout(
        title=dict(text=title, x=.04, font_size=16), height=440,
        margin=dict(l=0, r=0, t=48, b=0), font_color="#223859", showlegend=False,
        scene=dict(xaxis=dict(axis, title=x), yaxis=dict(axis, title=y),
                   zaxis=dict(axis, title=z, range=limits, rangemode="tozero"),
                   camera=dict(eye=dict(x=1.1, y=-1.85, z=1.1)),
                   aspectmode="manual", aspectratio=dict(x=1.45, y=.85, z=1),
                   dragmode=False))
    return fig


def stems(fig, xs, ys, zs, color, labels):
    # Separate stems keep negative values below zero and avoid connecting categories.
    def pairs(values, baseline=False):
        return [v for value in values for v in (0 if baseline else value, value, None)]

    fig.add_trace(go.Scatter3d(x=pairs(xs), y=pairs(ys), z=pairs(zs, True),
                               mode="lines", line=dict(width=7, color=color), hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=list(xs), y=list(ys), z=list(zs), mode="markers",
                               marker=dict(size=6, color=color, line=dict(width=1, color="white")),
                               text=labels, hovertemplate="%{text}<extra></extra>"))


def feature_importance_chart(view: BenchmarkView, selected: str) -> go.Figure:
    rows = [row for row in view.rankings if row.feature == selected]
    fig = scene(f"Важность {selected} по методам", "Метод", "Ранг", "Важность")
    fig.update_scenes(yaxis=dict(range=[len({row.feature for row in view.rankings})+.5, .5]))
    for row, color in zip(rows, ["#315ce0", "#00857c", "#ce721d", "#9251be", "#c24970"]):
        name = row.method.upper().replace("PERMUTATION", "Permutation").replace("_", "-")
        stems(fig, [name], [row.rank], [row.importance], color,
              [f"{name} · {selected}<br>Ранг {row.rank:g}<br>Важность {row.importance:.5g}"])
    return fig


def feature_data_charts(features: pd.DataFrame, target: pd.Series, selected: str) -> tuple[go.Figure, go.Figure]:
    from cardio_benchmark.data import NUMERIC_FEATURES

    numeric = selected in NUMERIC_FEATURES
    values = features[selected]
    if numeric:
        values = pd.cut(values, bins=10, duplicates="drop").astype("string")
    else:
        values = values.astype("string")
    groups = values.fillna("Пропуск")
    counts = pd.crosstab(groups, target)
    if numeric:
        counts = counts.reindex(features[selected].groupby(groups).min().sort_values().index)
    distribution = scene(f"Распределение {selected}", selected, "Класс", "Доля")
    distribution.update_scenes(xaxis=dict(type="category", tickangle=-35,
                                          ticktext=[v.split(",")[0].strip("(") for v in counts.index],
                                          tickvals=list(counts.index)))
    if numeric:
        association = scene(f"Связи с {selected}", "Признак", "Класс", "Спирмен", [-1, 1])
    else:
        association = scene(f"Доля класса 1 · {selected}", selected, "Наблюдений", "Доля", [0, 1])
        sizes = counts.sum(axis=1)
        rates = counts.get(1, 0) / sizes
        stems(association, counts.index, sizes, rates, "#00857c",
              [f"{selected}: {v}<br>Наблюдений: {sizes[v]}<br>Класс 1: {rates[v]:.1%}" for v in counts.index])
    for label, color in enumerate(["#315ce0", "#00857c"]):
        if label not in counts:
            continue
        name = f"Класс {label}"
        shares = counts[label] / counts[label].sum()
        stems(distribution, shares.index, [name]*len(shares), shares, color,
              [f"{name} · {v}<br>{share:.1%}" for v, share in shares.items()])
        if numeric:
            group = features.loc[target == label, list(NUMERIC_FEATURES)]
            corr = group.corr(method="spearman")[selected].drop(index=selected).dropna()
            stems(association, corr.index, [name]*len(corr), corr, color,
                  [f"{name} · {v}<br>Спирмен: {r:.3f}" for v, r in corr.items()])
    return distribution, association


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
                                  colorscale=["#eef0f3", "#dbe6f5", "#aecff9", "#609af0", "#174ab4"],
                                  text=agreement.round(2).values,
                                  texttemplate="%{text}", textfont_size=16, hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>"))
    if st.session_state.get("night"):
        figure.update_layout(paper_bgcolor="#101f35", font_color="#eaf3ff")
    figure.update_layout(height=360, margin=dict(l=12, r=12, t=25, b=24))
    return figure


def append_feedback(row: tuple) -> None:
    db_path = Path(os.environ.get("FEEDBACK_DB_PATH", Path(__file__).parent / ".feedback" / "reviews.sqlite3"))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path, timeout=10)) as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY,
                submitted_at TEXT NOT NULL,
                ease INTEGER NOT NULL,
                charts INTEGER NOT NULL,
                controls TEXT NOT NULL,
                export TEXT NOT NULL,
                comment TEXT NOT NULL
            )
        """)
        connection.execute(
            "INSERT INTO reviews (submitted_at, ease, charts, controls, export, comment) VALUES (?, ?, ?, ?, ?, ?)",
            row,
        )


def save_feedback(row: tuple) -> None:
    try:
        config = None if os.getenv("CARDIO_LOCAL_LAB") == "1" else st.secrets.get("feedback_google")
    except FileNotFoundError:
        config = None
    if config is None:
        append_feedback(row)
        return

    credentials = Credentials.from_service_account_info(
        dict(config["service_account"]),
        scopes=["https://www.googleapis.com/auth/spreadsheets"],
    )
    sheet_id = quote(config["spreadsheet_id"], safe="")
    cell_range = quote(config.get("range", "A:F"), safe="")
    url = f"https://sheets.googleapis.com/v4/spreadsheets/{sheet_id}/values/{cell_range}:append"
    with AuthorizedSession(credentials) as session:
        response = session.post(
            url,
            params={"valueInputOption": "RAW", "insertDataOption": "INSERT_ROWS"},
            json={"values": [list(row)]},
            timeout=10,
        )
        response.raise_for_status()


def render_feedback() -> None:
    if os.getenv("CARDIO_LOCAL_LAB") == "1":
        st.caption("Локальная лаборатория · отправка отзывов отключена.")
        return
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
        row = (datetime.now(timezone.utc).isoformat(timespec="seconds"),
               ease, charts, controls, export, comment)
        try:
            save_feedback(row)
        except (OSError, sqlite3.Error, KeyError, ValueError, GoogleAuthError, RequestException):
            st.error("Не удалось сохранить отзыв. Ответы остались в форме, попробуйте ещё раз позже.")
        else:
            st.success("Спасибо! Отзыв сохранён.")



def render_footer() -> None:
    st.markdown("<footer class='section-intro'>Cardio Feature Lab · Данные Cleveland (UCI). Результаты помогают сравнить методы и не являются медицинским заключением.</footer>", unsafe_allow_html=True)


def show_ecg(slot) -> None:
    wave = "M0 32 H32 Q38 22 44 32 H56 L62 39 L70 5 L78 55 L85 32 H98 Q110 13 122 32 H140"
    slot.markdown(f"""
<div class="ecg" role="status" aria-live="polite">
  <svg viewBox="0 0 280 60" aria-hidden="true">
    <g><path d="{wave}"/><path transform="translate(140 0)" d="{wave}"/></g>
    <g class="pulse"><path d="{wave}"/><path transform="translate(140 0)" d="{wave}"/></g>
  </svg>
  Сравниваем методы…
</div>""", unsafe_allow_html=True)


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        .ecg { background:linear-gradient(110deg,#edf5ff,#edfcf9); border:1px solid #d5e9f4; border-radius:16px; padding:10px 12px 14px; text-align:center; font-size:.9rem; font-weight:600; }
        .ecg svg { display:block; width:100%; fill:none; stroke:#b8d7e5; stroke-width:2.5; stroke-linejoin:round; stroke-linecap:round; }
        .ecg .pulse { stroke:#007f83; filter:drop-shadow(0 1px 3px #23b8ae55); animation:ecg-sweep 1.65s linear infinite; }
        @keyframes ecg-sweep { from {clip-path:inset(0 100% 0 -45%)} to {clip-path:inset(0 -45% 0 100%)} }
        @media(prefers-reduced-motion:reduce){.ecg .pulse{animation:none}}
        :root { --ink:#15213a; --muted:#60708f; --line:#dce6f3; --blue:#356ae6; }
        html, body, .stApp, [data-testid="stAppViewContainer"] { color-scheme: light !important; color:var(--ink) !important; }
        .stApp, [data-testid="stAppViewContainer"] {
            background:radial-gradient(ellipse at 82% 43%,#ffffffde,transparent 44%),
                       linear-gradient(135deg,#fcfeff 4%,#e6f2ff 51%,#c9dfff 100%) !important;
        }
        [data-testid="stSidebar"], [data-testid="stSidebarContent"] { background:linear-gradient(160deg,#f8fcff,#e6f1ff 65%,#f2f8ff) !important; color:var(--ink) !important; }
        [data-testid="stSidebar"] .st-key-start_run button {
            background:linear-gradient(110deg,#244fc5,#3369df,#1156b9) 0% 50% / 200% 100% !important;
            transition:background-position .45s ease, transform .2s ease, box-shadow .2s ease;
        }
        [data-testid="stSidebar"] .st-key-start_run button:hover { background-position:100% 50% !important; }
        [data-testid="stSidebar"] .st-key-reset_run button {
            background:#ffffffcc !important; border:1px solid #bdd4f7; box-shadow:none; padding:.55rem;
        }
        [data-testid="stSidebar"] .st-key-reset_run button * { color:#234fa8 !important; }
        [data-testid="stSidebar"] .st-key-reset_run button:hover { background:white !important; border-color:#749ee9; }
        [data-testid="stSidebarContent"] {
            height:100%; max-height:100dvh; min-height:0;
            overflow-y:auto !important; overscroll-behavior-y:contain;
            padding-bottom:calc(1.5rem + env(safe-area-inset-bottom));
            box-sizing:border-box;
        }
        [data-testid="stSidebarUserContent"] { flex-shrink:0; }
        [data-testid="stSidebar"] hr { margin:.4rem 0; }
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
        .st-key-open_feature_details button {
            border-color:#c8dafa; border-radius:16px;
            background:linear-gradient(110deg,#f6faff,#e9f2ff);
            color:#234dad;
        }
        .feature-card { background:#fff; border:1px solid var(--line); border-radius:18px; padding:1rem 1.15rem; margin:.5rem 0; box-shadow:0 8px 24px rgba(56,94,142,.07); }
        .feature-card strong { display:block; font-size:1.12rem; margin-bottom:.3rem; }
        .feature-card span { color:var(--muted); font-size:.9rem; }
        .feature-card strong {display:flex;align-items:center;justify-content:space-between}
        .feature-card small {font-size:.82rem;padding:.2rem .65rem;border-radius:20px}
        .rank-values {display:flex;gap:.45rem;flex-wrap:wrap}
        .rank-values span {flex:1;text-align:center;font-size:.75rem}
        .rank-values b {display:block;border-radius:9px;padding:.35rem;margin-top:.25rem;font-size:.95rem}
        @media(prefers-reduced-motion:no-preference) {
          [class*="st-key-rank_reveal_"] [data-testid="stDataFrame"] {animation:rows-in .65s steps(13,end)}
          .feature-card {animation:card-in .28s ease-out var(--delay) backwards}
        }
        @keyframes rows-in {from {clip-path:inset(0 0 calc(100% - 36px) 0)} to {clip-path:inset(0)}}
        @keyframes card-in {from {opacity:0;transform:translateY(7px)} to {opacity:1;transform:none}}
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
        [data-testid="stMain"] {container-type:inline-size}
        [data-testid="stElementContainer"]:has(.rank-bg) {
            position:fixed; inset:0 0 0 auto; width:100cqw; max-width:none; pointer-events:none; overflow:hidden;
        }
        .rank-bg {display:none;opacity:.14;color:#1859db}
        @container (min-width:900px) {
            .block-container {padding-inline:5rem}
            .rank-bg {
                display:block; position:absolute; inset:0;
                --gutter:calc(max(0px, 50cqw - 590px) + 5rem);
            }
            .rank-bg span {
                position:absolute; inset-block:0; width:2px; background:currentColor;
            }
            .rank-bg span:first-child {left:calc(var(--gutter) * .32)}
            .rank-bg span:nth-child(2) {left:calc(var(--gutter) * .68);color:var(--rank-accent,#008c99)}
            .rank-bg span:last-child {right:calc(var(--gutter) * .5)}
            .rank-bg span::after {
                content:""; position:absolute; top:-14px; left:-6px;
                width:14px; height:14px; border-radius:50%; background:currentColor;
                animation:rank-descent 16s linear infinite -3s;
            }
            .rank-bg span:nth-child(2)::after {animation-delay:-11s}
            .rank-bg span:last-child::after {animation-delay:-7s}
        }
        @keyframes rank-descent {
            to {transform:translateY(calc(100vh + 14px))}
        }
        .hero {background:linear-gradient(110deg,#fff 25%,#edf6ff66);border-radius:26px}
        .hero::after {display:none}
        .hero p {max-width:65%}
        [data-testid="stPlotlyChart"],[data-testid="stForm"] {background:#ffffffed;border:1px solid #dce6f3;border-radius:20px;overflow:hidden;box-shadow:0 10px 32px #2445790d}
        @media(max-width:760px){.hero p{max-width:100%}}
        @media(prefers-reduced-motion:reduce){.rank-bg{display:none}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_tables(table, columns):
    methods = [c.removeprefix("Ранг ") for c in columns]
    compact = table[["Признак", *columns, "Разница рангов"]].copy()
    compact.columns = ["Признак", *methods, "Δ"]
    maximum = max(1, len(table) - 1)

    def blue_style(strength):
        palette = ["#ffffff", "#edf4ff", "#d9e8ff", "#b5d1ff", "#89b4ff", "#3565cf", "#204ba9"]
        level = round(max(0, min(1, strength)) * (len(palette) - 1))
        ink = "#ffffff" if level >= 5 else "#102648"
        return f"background-color: {palette[level]}; color: {ink}"

    def rank_style(value):
        return blue_style((4 - value) / 3 if value <= 3 else 0)

    def delta_style(value):
        return blue_style(value / maximum)

    with st.container(key="desktop_rank_table"):
        styled = compact.style.map(rank_style, subset=methods).map(delta_style, subset=["Δ"])
        styled.format("{:g}", subset=methods + ["Δ"])
        config = {name: st.column_config.NumberColumn(width=54) for name in methods}
        config["Permutation"] = st.column_config.NumberColumn("Perm.", help="Permutation", width=58)
        config["MDI-OOB"] = st.column_config.NumberColumn("OOB", help="MDI-OOB", width=52)
        config["Δ"] = st.column_config.NumberColumn(help="Разница рангов MDI и Permutation", width=45)
        config["Признак"] = st.column_config.TextColumn(width=88, pinned=True)
        with st.container(key=f"rank_reveal_{st.session_state.get('run_count', 0)}"):
            st.dataframe(styled, column_config=config, width="stretch", height="content", hide_index=True)
    with st.container(key="mobile_rank_cards"):
        cards = []
        for i, row in compact.iterrows():
            cells = "".join(
                f'<span>{name}<b style="{rank_style(row[name])}">{row[name]:g}</b></span>'
                for name in methods)
            cards.append(f"""<div class="feature-card" style="--delay:{i*45}ms">
                <strong>{escape(str(row["Признак"]))}<small style="{delta_style(row["Δ"])}">Δ {row["Δ"]:g}</small></strong>
                <div class="rank-values">{cells}</div></div>""")
        st.html("".join(cards))
    st.caption("Цветом выделены места 1–3. Δ — разница рангов MDI и Permutation. Чем насыщеннее синий, тем больше разница.")
    with st.expander("Показать значения важности"):
        values = table[["Признак"] + ["Важность " + name for name in methods]].copy()
        values.columns = ["Признак", *methods]
        styled = values.style.format("{:.4f}", subset=methods)
        def importance_style(value, scale):
            return blue_style(value / scale if scale else 0)

        for name in methods:
            styled.map(importance_style, subset=[name], scale=max(0, values[name].max()))
        st.dataframe(styled, width="stretch", hide_index=True,
                     column_config={"Признак": st.column_config.TextColumn(pinned=True)})
        st.caption("Чем насыщеннее синий, тем выше важность внутри метода. Нулевые и отрицательные значения показаны на белом фоне.")


def reset_parameters():
    st.session_state.update(run_seed=42, run_test_size=0.2, run_repeats=10, run_shap=False, run_boruta=False)


def render_feature_details(view, feature_names, *, scroll_to_section):
    st.subheader("Срез по выбранному признаку", anchor="feature-details")
    selected = st.selectbox(
        "Выберите признак или нажмите точку на графике", feature_names, key="detail_feature"
    )
    if scroll_to_section:
        st.html(
            """<script>
            requestAnimationFrame(() => {
                document.getElementById("feature-details")?.scrollIntoView({block: "start"});
            });
            </script>""",
            unsafe_allow_javascript=True,
        )
    st.caption("Наведите на точку, чтобы увидеть значения. Первый график показывает оценки методов. Следующие два описывают исходные данные внутри классов; они не означают причинную связь.")
    # Plotly's 3D canvas can consume wheel events even with camera controls disabled.
    st.html("""
        <style>
        [class*="st-key-fixed3d_"], [class*="st-key-fixed3d_"] * {
            touch-action: pan-y pinch-zoom !important;
        }
        </style>
        <script>
        if (!window.cardioScrollInstalled) {
            const passToPage = event => {
                if (event.target.closest?.('[class*="st-key-fixed3d_"]')) {
                    event.stopPropagation();
                }
            };
            for (const type of ['wheel', 'touchmove']) {
                document.addEventListener(type, passToPage, {capture:true, passive:true});
            }
            window.cardioScrollInstalled = true;
        }
        </script>
    """, unsafe_allow_javascript=True)
    render_fixed_chart(feature_importance_chart(view, selected), "fixed3d_importance")

    try:
        from cardio_benchmark.data import load_cleveland
        features, target = load_cleveland(cleveland_path())
    except (ImportError, OSError, ValueError) as error:
        st.info(f"Графики исходных данных недоступны: {error}")
    else:
        distribution, association = feature_data_charts(features, target, selected)
        left, right = st.columns(2)
        with left:
            render_fixed_chart(distribution, "fixed3d_distribution")
            st.caption("Доли внутри каждого класса. Для числовых признаков показаны интервалы, на оси — их левые границы.")
        with right:
            render_fixed_chart(association, "fixed3d_association")
            st.caption("Для числового признака — корреляции Спирмена; для категориального — доля класса 1 по значениям.")


def open_section(name):
    st.session_state.section = name


def main() -> None:
    if "section" not in st.session_state and st.query_params.get("view") == "network":
        st.session_state.update(section="Сеть признаков", night=True)
    apply_styles()
    st.html(Path(__file__).with_name("controls.css"))
    if st.sidebar.toggle("Тёмная тема", key="night"):
        st.html(Path(__file__).with_name("night.css"))
    pages = ["Методы важности", "Сеть признаков", "Выборки и обучение", "Сравнить модели"]
    local = os.getenv("CARDIO_LOCAL_LAB") == "1"
    if local:
        pages.append("Загрузить CSV")
    section = st.sidebar.radio("Раздел", pages, key="section")
    if section != st.session_state.get("last_section"):
        st.session_state.pop("comparison_report", None)
        st.session_state.last_section = section
    if section in ("Сравнить модели", "Загрузить CSV"):
        from comparison_view import show_comparison
        show_comparison(section == "Загрузить CSV")
        return
    if section == "Сеть признаков":
        from network import render_network
        render_network()
        return
    if section == "Выборки и обучение":
        from ml1_view import show_protocol
        show_protocol()
        return
    st.markdown(rank_background(), unsafe_allow_html=True)
    st.markdown(
        """<section class="hero"><div class="eyebrow">Cardio Feature Lab</div>
        <h1>Сравнение важности<br>признаков сердца</h1>
        <p>Единый бенчмарк помогает исследователю сравнить важность 13 признаков сердца, увидеть расхождение методов и скачать воспроизводимый результат.</p></section>""",
        unsafe_allow_html=True,
    )

    st.button("Открыть сеть признаков", icon=":material/hub:", width="stretch",
              on_click=open_section, args=("Сеть признаков",), key="goto_network")
    with st.container(horizontal=True, gap="small"):
        st.button("Сравнить модели", type="primary", on_click=open_section, args=("Сравнить модели",), key="goto_models")
        if local:
            st.button("Загрузить CSV", icon=":material/upload:", on_click=open_section, args=("Загрузить CSV",), key="goto_csv")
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
        run_clicked = st.button("Запустить сравнение", type="primary", width="stretch", key="start_run")
        progress = st.empty()
        seed = st.number_input("Seed", min_value=0, max_value=4294967295, value=42, step=1, key="run_seed")
        test_size = st.slider("Отложенная доля", 0.1, 0.4, 0.2, 0.05, key="run_test_size")
        repeats = st.slider("Число перестановок", 5, 30, 10, key="run_repeats")
        include_shap = st.checkbox("Добавить SHAP", value=False, disabled=is_demo, key="run_shap")
        include_boruta = st.checkbox("Добавить Boruta", disabled=is_demo, key="run_boruta")
        st.caption("Метрика модели: ROC‑AUC")
        st.button("Сбросить параметры", icon=":material/restart_alt:", key="reset_run",
                  width="stretch", on_click=reset_parameters)

    if is_demo:
        st.markdown('<span class="mode-pill">Учебный пример · 3 признака</span>', unsafe_allow_html=True)

    if run_clicked:
        config = {"seed": int(seed), "test_size": float(test_size), "n_repeats": int(repeats), "metric": "roc_auc", "include_shap": include_shap, "include_boruta": include_boruta}
        try:
            show_ecg(progress)
            try:
                view = normalize_result(runner(config))
            finally:
                progress.empty()
            st.session_state["benchmark_view"] = view
            st.session_state["benchmark_config"] = dict(view.config or config)
            st.session_state["run_count"] = st.session_state.get("run_count", 0) + 1
            st.session_state["just_completed"] = True
            st.session_state["show_feature_details"] = False
        except Exception:  # Do not expose paths or internal exception text.
            st.session_state.pop("benchmark_view", None)
            st.error("Проверьте Cleveland, его контрольную сумму и настройки запуска.")
            return

    view: BenchmarkView | None = st.session_state.get("benchmark_view")
    if view is None:
        video_path = Path(__file__).parent / "assets/demo_walkthrough.mp4"
        if video_path.is_file():
            st.subheader("Как пользоваться сайтом")
            st.video(video_path)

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
    if view.config.get("include_boruta"):
        st.caption("Boruta обучает вспомогательные леса на train и считает долю побед над теневыми признаками. У методов разные шкалы, сравнивайте ранги.")
    st.caption("Ранг 1 — самый высокий. По горизонтали — признаки, цвет линии обозначает метод. Нажмите на точку, чтобы выбрать признак, затем откройте его графики кнопкой под обзором рангов.")
    chart_col, table_col = st.columns([1.25, 1], gap="large")
    with chart_col:
        st.subheader("Обзор рангов")
        columns = [c for c in table if c.startswith("Ранг ")]
        event = rank_scene(data=dict(dark=st.session_state.night, manual=st.session_state.get("detail_feature"), features=table["Признак"].tolist(),
                                     methods=[c[5:] for c in columns],
                                     ranks=[table[c].tolist() for c in columns]),
                           key="rank_overview", on_feature_change=lambda: None)
    clicked = event.feature
    with table_col:
        st.subheader("Таблица сравнения")
        render_tables(table, columns)

    with st.expander("Сетка согласованности методов"):
        st.caption("Коэффициенты Спирмена между полными рейтингами текущего прогона. При новом запуске с другими параметрами сетка пересчитывается.")
        st.plotly_chart(agreement_chart(table), theme=None, width="stretch", config={"displayModeBar": False})

    feature_names = table["Признак"].tolist()
    if clicked in feature_names and clicked != st.session_state.get("detail_feature"):
        st.session_state["detail_feature"] = clicked
        st.rerun()
    elif st.session_state.get("detail_feature") not in feature_names:
        st.session_state["detail_feature"] = feature_names[0]
    feature = st.session_state["detail_feature"]
    open_details = chart_col.button(
        f"Перейти к трём графикам · {feature}",
        key="open_feature_details",
        icon=":material/arrow_downward:",
        width="stretch",
    )
    if open_details:
        st.session_state["show_feature_details"] = True
    if st.session_state.get("show_feature_details"):
        render_feature_details(view, feature_names, scroll_to_section=open_details)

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
