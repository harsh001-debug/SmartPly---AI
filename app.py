"""Four pages for exploring the benchmark and checking one machine reading."""
from datetime import datetime
from html import escape

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from config import CSV, FEATURES, HIGH, MEDIUM, MODEL, REPORT, ROOT, TARGET, TYPES
from data_processing import load_data
from database import get_history, init_database, save_model_info, save_prediction
from prediction import load_model, predict

st.set_page_config(page_title="SmartPly AI", page_icon=":material/layers:", layout="wide")
st.html(ROOT / "styles.css")
TEAL, GRID, INK = "#087970", "#E5EBEF", "#425568"
LABELS = ["Product type", "Air temperature (K)", "Process temperature (K)",
          "Rotational speed (rpm)", "Torque (Nm)", "Tool wear (min)"]


@st.cache_resource
def resources(file_times):
    # A retrained model changes the file times and invalidates the cache.
    model, report = load_model()
    engine = init_database()
    save_model_info(engine, report)
    return model, report, engine, load_data()


def heading(title, description, action=False):
    with st.container(key="heading", horizontal=True, vertical_alignment="center"):
        with st.container():
            st.title(title, anchor=False)
            st.write(description)
        if action:
            st.page_link(check_page, label="Check a reading", icon=":material/add:")


def metrics(items):
    """Show related numbers together, with a two-column layout on phones."""
    cells = "".join(f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in items)
    st.html(f'<dl class="metrics">{cells}</dl>')


def chart(fig, height=240):
    fig.update_layout(height=height, margin=dict(t=10, b=12, l=4, r=8),
                      paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(color=INK, size=13), showlegend=False)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True, title_standoff=8)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True, title_standoff=8)
    st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar": False})


def overview():
    result = report["results"][report["selected"]]
    counts = result["risk_counts"]
    (_, false_alerts), (missed, caught) = result["matrix"]
    total = report["test_size"]
    failures = missed + caught
    alerts = counts["High"]
    heading("Maintenance overview", f"How {report['selected']} classified the test readings.", True)
    metrics([("Test readings", f"{total:,}"), ("Predicted normal", f"{total-alerts:,}"),
             ("Failure alerts", f"{alerts:,}"), ("Actual failures", f"{failures:,}")])

    left, right = st.columns(2)
    with left.container(border=True, key="panelRisk"):
        st.subheader("Risk levels", anchor=False)
        # The ring and its text use the same three counts.
        rows = "".join(
            f'<div class="risk-row"><span class="{band}">{band}</span>'
            f'<b>{n:,}</b><span>{n/total:.1%}</span></div>'
            for band, n in counts.items()
        )
        st.html(f"""<div class="distribution">
            <div class="ring" style="--low-end:{counts['Low']/total:.4%};
                --medium-end:{1-alerts/total:.4%}" aria-hidden="true">
                <div><strong>{total:,}</strong>readings</div>
            </div><div>{rows}</div></div>""")
    with right.container(border=True, key="panelResults"):
        st.subheader("How reliable were the alerts?", anchor=False)
        for label, denominator, detail in [
            ("Failures detected", failures, f"{caught} of {failures} failures detected, {missed} missed."),
            ("Correct alerts", alerts, f"{caught} of {alerts} alerts correct, {false_alerts} false alarms."),
        ]:
            if denominator:
                ratio = caught / denominator
                st.html(f"""<div class="measure">
                    <div class="line"><b>{label}</b><strong>{ratio:.1%}</strong></div>
                    <div class="track"><div style="width:{ratio:.2%}"></div></div>{detail}</div>""")
            else:
                st.write("No alerts to evaluate.")

    with st.container(border=True, key="panelDataset"):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container():
                st.subheader("Full dataset", anchor=False)
                st.write(f"{df[TARGET].sum():,} failures across {len(df):,} readings ({df[TARGET].mean():.2%}).")
            field = st.selectbox("Measurement", FEATURES[1:], index=2, width=246,
                                 format_func=lambda f: LABELS[FEATURES.index(f)], label_visibility="collapsed")
        fig = px.histogram(df, x=field, nbins=45, color_discrete_sequence=[TEAL])
        fig.update_layout(bargap=.12, yaxis_title="Readings", xaxis_title=None)
        fig.update_traces(hovertemplate="%{x}<br>%{y:,} readings<extra></extra>")
        chart(fig, 208)
        st.caption(f"Average {df[field].mean():,.1f}. Values range from {df[field].min():,} to {df[field].max():,}.")
    with st.expander("Browse all readings"):
        table = df[["UDI", *FEATURES]].copy()
        table.columns = ["Record", *LABELS]
        table["Actual outcome"] = df[TARGET].map({0: "Normal", 1: "Failure"})
        st.dataframe(table, hide_index=True, width="stretch")


def prediction_form():
    heading("Check a reading", "Enter machine measurements or try a sample from the dataset.")
    left, right = st.columns([3, 2])
    with left.container(border=True, key="panelForm"):
        st.subheader("Machine readings", anchor=False)
        sample = st.selectbox("Starting values", [0, 1, 1392],
                              format_func=lambda n: f"Sample reading {n}" if n else "Manual entry")
        values = ["L", 300.0, 310.0, 1500, 40.0, 100]
        if sample:
            values = df.loc[df["UDI"] == sample, FEATURES].iloc[0].tolist()
        cols = st.columns(2)
        inputs = {"Type": cols[0].selectbox(LABELS[0], TYPES, index=TYPES.index(values[0]),
                                           key=f"type-{sample}", help="L, M and H are the three product grades in this dataset.")}
        for i, field in enumerate(FEATURES[1:], start=1):
            if i % 2 == 0:
                cols = st.columns(2)
            whole = field in (FEATURES[3], FEATURES[5])
            number = int if whole else float
            low, high = map(number, report["ranges"][field])
            inputs[field] = cols[i % 2].number_input(
                LABELS[i], min_value=low, max_value=high, value=number(values[i]),
                step=1 if whole else 0.1, format="%d" if whole else "%.1f",
                key=f"{sample}-{field}", help=f"Training range from {low:,} to {high:,}.")
        submitted = st.button("Check risk", type="primary", icon=":material/monitor_heart:", width="stretch")

    with right.container(border=True, key="panelOutcome"):
        st.subheader("Risk assessment", anchor=False)
        if submitted:
            try:
                result = predict(model, report, inputs)
            except ValueError as error:
                st.error(str(error))
                return
            label = "Failure predicted" if result["prediction"] else "Normal operation predicted"
            st.html(f"""<div class="outcome {result['risk']}">{result['risk']} risk</div>
                <div class="score">{result['score']:.3f} <span>out of 1</span></div>
                <b>{label}</b>""")
            try:
                save_prediction(engine, inputs, result)
                st.caption("Saved to prediction history.")
            except SQLAlchemyError:
                st.warning("The prediction is ready, but the database could not save it.")
        else:
            st.write("Select **Check risk** to see the result and save this reading to history.")
        st.divider()
        st.markdown("**How to read the score**")
        st.html(f"""<div class="bands">
            <div class="line"><b class="Low">Low</b>Below {MEDIUM:.2f}</div>
            <div class="line"><b class="Medium">Medium</b>{MEDIUM:.2f} to below {HIGH:.2f}</div>
            <div class="line"><b class="High">High</b>{HIGH:.2f} and above</div></div>""")
        st.write("Only high scores trigger a failure alert.")
        st.caption("The score describes this reading. It cannot tell you the chance or timing of a future failure.")


def performance():
    name = report["selected"]
    heading("Model performance", f"{name} had the highest average F1 score during training validation.")
    selected = st.selectbox("Model to inspect", list(report["results"]),
                            index=list(report["results"]).index(name), width=320)
    result = report["results"][selected]
    scores = result["metrics"]
    metrics([("Accuracy", f"{scores['Accuracy']:.1%}"), ("Precision", f"{scores['Precision']:.1%}"),
             ("Recall", f"{scores['Recall']:.1%}"), ("F1 score", f"{scores['F1']:.3f}")])
    (tn, fp), (fn, tp) = result["matrix"]
    left, right = st.columns(2)
    with left.container(border=True, key="panelMatrix"):
        st.subheader("Predictions vs. actual outcomes", anchor=False)
        st.write(f"{selected} detected {tp} of {tp+fn} failures in {report['test_size']:,} test readings.")
        st.html(f"""<table class="matrix"><caption>Confusion matrix</caption>
            <thead><tr><th>Actual</th><th>Predicted normal</th><th>Failure alert</th></tr></thead>
            <tbody><tr><th>Normal</th><td>{tn:,}<small>Correct</small></td>
            <td>{fp:,}<small>False alarms</small></td></tr><tr><th>Failure</th>
            <td>{fn:,}<small>Missed</small></td><td>{tp:,}<small>Detected</small></td></tr></tbody></table>""")
    with right.container(border=True, key="panelWeights"):
        st.subheader("What influenced Random Forest?", anchor=False)
        weights = pd.Series(report["importance"]).sort_values()
        weights.index = [LABELS[FEATURES.index(f)].split(" (")[0] for f in weights.index]
        fig = px.bar(x=weights.values, y=weights.index, orientation="h",
                     text=weights.values, color_discrete_sequence=[TEAL])
        fig.update_traces(texttemplate="%{x:.1%}", textposition="outside",
                          hovertemplate="%{y} %{x:.1%}<extra></extra>")
        fig.update_layout(xaxis_title=None, yaxis_title=None, bargap=.45)
        fig.update_xaxes(visible=False, range=[0, weights.max()*1.55])
        chart(fig, 216)
        st.caption("Longer bars mean more influence on the model. They do not prove what caused a failure.")
    with st.expander("What do the scores mean?"):
        st.markdown("""
- **Accuracy** measures how often the prediction was right.
- **Precision** measures how many alerts were correct. We show zero if there were no alerts.
- **Recall** measures how many actual failures the model detected.
- **F1** combines precision and recall. It drops when either score is low.
- **ROC-AUC** measures how well a model ranks failures above normal readings across thresholds.
""")
    with st.expander("Compare all models and training details"):
        st.write("The first two scores are averages from three validation rounds on training data. The remaining scores use the test set.")
        rows = {k: {**report["validation"][k], **r["metrics"]} for k, r in report["results"].items()}
        table = pd.DataFrame(rows).T.rename(columns={"CV F1": "Validation F1", "CV Recall": "Validation recall"})
        st.dataframe(table.style.format("{:.3f}"), width="stretch")
        st.write(f"Trained on {report['train_size']:,} UCI AI4I 2020 readings. Version {report['version']}.")
        if "coefficients" in report:
            st.dataframe(pd.Series(report["coefficients"], name="Coefficient"))
    with st.expander("ROC and precision-recall curves"):
        st.write(f"These curves show how changing the alert threshold affects {selected}.")
        left, right = st.columns(2)
        for col, title, key, xlabel, ylabel in [
            (left, "ROC curve", "roc", "False positive rate", "True positive rate"),
            (right, "Precision-recall curve", "pr", "Recall", "Precision"),
        ]:
            with col:
                st.subheader(title, anchor=False)
                x, y = result[key]
                fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", line_color=TEAL))
                if key == "roc":
                    fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line=dict(dash="dot", color=INK))
                fig.update_xaxes(title=xlabel, range=[0, 1.01])
                fig.update_yaxes(title=ylabel, range=[0, 1.03])
                chart(fig)


def history():
    heading("Prediction history", "Open a saved result to review its measurements. All times are in UTC.", True)
    rows = get_history(engine)
    if rows.empty:
        st.info("No predictions yet. Check a reading to save your first result.")
        return
    with st.container(horizontal=True, vertical_alignment="bottom"):
        band = st.selectbox("Risk level", ["All levels", "High", "Medium", "Low"], width=200)
        if band != "All levels":
            rows = rows[rows["risk"] == band]
        if not rows.empty:
            st.download_button("Download CSV", rows.to_csv(index=False), "predictions.csv",
                               "text/csv", icon=":material/download:")
    if rows.empty:
        st.info("No predictions match this risk level.")
        return
    # Show a short summary first. Native disclosure rows work with a keyboard and on phones.
    page = st.number_input("Page", 1, (len(rows)+19)//20) if len(rows) > 20 else 1
    entries = []
    for row in rows.iloc[(page-1)*20:page*20].itertuples(index=False):
        label = "Failure" if row.prediction else "Normal"
        risk = escape(row.risk)
        date = datetime.fromisoformat(row.created_utc).strftime("%d %b %Y, %H:%M:%S")
        details = zip(LABELS, [row.product_type, row.air_k, row.process_k, row.rpm, row.torque_nm, row.wear_min])
        cells = "".join(f"<div>{k}<b>{escape(str(v))}</b></div>" for k, v in details)
        entries.append(f"""<details><summary><time>{date}</time><b class="{risk}">{risk} risk</b>
            <span>Score {row.score:.3f}</span><span>{label}</span></summary>
            <div class="readings">{cells}</div><p>Model version {escape(row.version)}</p></details>""")
    st.html('<div class="history">' + "".join(entries) + "</div>")


try:
    times = tuple(path.stat().st_mtime_ns for path in (CSV, MODEL, REPORT))
    model, report, engine, df = resources(times)
except (OSError, ValueError, KeyError, SQLAlchemyError, EOFError) as error:
    st.error("SmartPly could not load the dataset, model or database.")
    st.write(str(error))
    st.code("python train_model.py")
    st.stop()

check_page = st.Page(prediction_form, title="Check a reading", url_path="check", icon=":material/monitor_heart:")
pages = [
    st.Page(overview, title="Overview", default=True, icon=":material/grid_view:"),
    check_page,
    st.Page(history, title="Prediction history", url_path="history", icon=":material/history:"),
    st.Page(performance, title="Model performance", url_path="performance", icon=":material/query_stats:"),
]
current = st.navigation(pages, position="hidden")
with st.sidebar:
    st.html('<div class="brand"><i></i>SmartPly AI</div><div class="tagline">Predictive maintenance</div>')
    for page in pages:
        st.page_link(page, width="stretch")
    trained = datetime.fromisoformat(report["trained_utc"]).strftime("%d %b %Y")
    st.html(f"""<div class="model-info">Active model<b>{report['selected']}</b>Trained {trained}</div>""")
    st.markdown("[UCI AI4I 2020 dataset](https://doi.org/10.24432/C5HS5C)")
    st.caption("Synthetic data for an independent student project.")
current.run()
