"""An interactive view of the team export, no external scripts."""
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent

def network_data(folder):
    frames = [pd.read_csv(folder / f"rankings_seed_{seed}.csv").assign(seed=seed)
              for seed in range(42, 52)]
    df = pd.concat(frames)
    labels = {"Все методы": None, "MDI": "mdi", "MDI-OOB": "mdi_oob",
              "Permutation": "permutation", "SHAP": "shap", "Boruta": "boruta"}
    out = {}
    for label, method in labels.items():
        subset = df if method is None else df[df.method == method]
        wide = subset.pivot(index=["method", "seed"], columns="feature", values="rank")
        if wide.shape != (50 if method is None else 10, 13) or wide.isna().any().any():
            raise ValueError("Неполный набор рангов")
        order = wide.mean().sort_values().index
        corr = wide[order].corr(method="spearman")
        edges = [[i, j, float(corr.iloc[i, j])] for i in range(len(order))
                 for j in range(i) if pd.notna(corr.iloc[i, j])]
        out[label] = dict(names=order.tolist(), ranks=wide[order].mean().tolist(), edges=edges)
    return out


def render_network():
    st.title("Связи признаков")
    st.caption("Cleveland  /  Random Forest  /  10 разбиений  /  seed 42–51")
    graph = st.components.v2.component(
        "ml1_network",
        html="""<section class="net">
        <header><select aria-label="Метод"></select>
        <label>Порог |ρ| <input type="range" min="0" max="0.9" step="0.05" value="0.25"><b>0,25</b></label>
        <button class="reset">Все связи</button></header>
        <div class="grid"><article><div class="space"><canvas aria-hidden="true" width="640" height="474"></canvas><svg viewBox="0 0 640 474" aria-label="Сеть рангов признаков"></svg></div>
        <div class="legend"><span>━━ В одном направлении</span><span>┄┄ В разных</span></div>
        <output aria-live="polite"></output></article>
        <aside><div class="cap">Признак <span>Среднее место</span></div><div class="list"></div></aside></div>
        </section>""",
        css=(ROOT / "network.css").read_text(encoding="utf-8"),
        js=(ROOT / "network.js").read_text(encoding="utf-8"),
    )
    graph(data=dict(dark=st.session_state.night,
                    methods=network_data(ROOT / "results/ml1-final")), key="netview")
    st.markdown("**Крупнее круг — выше среднее место.** Выберите признак на карте или в списке. Сплошная линия означает, что два места обычно меняются в одном направлении, пунктирная — в разных. Чем толще линия, тем сильнее связь.")
    with st.expander("Что именно измеряет сеть"):
        st.write("Каждое место берётся из сохранённых рейтингов ML1 × ML4. Для каждой пары признаков считаем Спирмена между их местами по 10 запускам одного метода или по 50 комбинациям метода и запуска. Во втором случае на результат влияет и разница между методами.")
        st.write("Неопределённые связи при постоянных рангах пропускаются. Порог фильтрует линии по модулю корреляции. Ранги конкурируют за места, разбиения пересекаются. Это описательная связь рейтингов, а не зависимость между медицинскими показателями и не причинность.")
