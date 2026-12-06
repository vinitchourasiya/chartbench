"""
ChartBench demo app (Streamlit).
Run (from the project folder):
    pip install streamlit pandas
    streamlit run app.py
Read-only for visual_tasks/, so it is safe to open while eval.py is still running.
"""
import json
import os
import random

import pandas as pd
import streamlit as st

import generate_tasks as gt

st.set_page_config(page_title="ChartBench", layout="wide")
st.title("ChartBench")
st.caption("Verified chart-reading tasks for evaluating frontier multimodal AI. "
           "Every answer is computed from the data the chart was drawn from, never by a model.")


def load_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # file may be mid-write by eval.py
    return rows


def count_valid(tasks):
    ok = 0
    for t in tasks:
        again = gt.solve(t["data"], t["qtype"], t["params"])
        no_ties = len(set(t["data"].values())) == len(t["data"])
        if again == t["answer"] and no_ties and os.path.exists(t["image"]):
            ok += 1
    return ok


tab1, tab2, tab3 = st.tabs(["1. Generate tasks", "2. Model results", "3. How answers are verified"])

# ---------------- Tab 1: generate + browse ----------------
with tab1:
    c1, c2, c3 = st.columns(3)
    n = c1.slider("Number of tasks", 4, 40, 12, step=4)
    seed = c2.number_input("Random seed", value=7, step=1)
    if c3.button("Generate new tasks", type="primary"):
        gt.OUT = "demo_tasks"  # separate folder, never touches visual_tasks/
        random.seed(int(seed))
        st.session_state["demo"] = gt.generate(int(n))

    tasks = st.session_state.get("demo") or load_jsonl("demo_tasks/tasks.jsonl") or load_jsonl("visual_tasks/tasks.jsonl")
    if not tasks:
        st.info("Click 'Generate new tasks' to create charts.")
    else:
        valid = count_valid(tasks)
        st.success(f"Validation: {valid} / {len(tasks)} tasks passed "
                   "(answer recomputed from data, no ties, image exists)")
        labels = [f"{t['id']}  |  {t['chart_type']}  |  {t['difficulty']}" for t in tasks]
        pick = st.selectbox("Browse a task", labels)
        t = tasks[labels.index(pick)]
        left, right = st.columns(2)
        left.image(t["image"], use_container_width=True)
        right.subheader("Question")
        right.write(t["question"])
        right.caption(f"Chart: {t['chart_type']}  |  Difficulty: {t['difficulty']}  |  Type: {t['qtype']}")
        if right.checkbox("Reveal verified answer"):
            right.success(f"Answer: {t['answer']}")
            right.caption("Computed from the source data below, not by any AI model.")
            right.dataframe(pd.DataFrame({"category": list(t["data"].keys()), "value": list(t["data"].values())}))

# ---------------- Tab 2: results ----------------
with tab2:
    st.button("Refresh results")
    res = load_jsonl("visual_tasks/results.jsonl")
    if not res:
        st.info("No results yet. Run `python eval.py` to evaluate a model.")
    else:
        df = pd.DataFrame(res)
        df["correct"] = df["correct"].astype(bool)
        if "model" in df.columns and df["model"].nunique() > 1:
            chosen = st.selectbox("Model", sorted(df["model"].dropna().unique()))
            df = df[df["model"] == chosen]
        model_name = df["model"].iloc[0] if "model" in df.columns and len(df) else "model"
        st.metric(f"Overall accuracy ({model_name})", f"{df['correct'].mean() * 100:.1f}%",
                  f"{int(df['correct'].sum())} / {len(df)} correct", delta_color="off")
        cols = st.columns(3)
        for col, key, title in zip(cols, ["chart_type", "difficulty", "qtype"],
                                   ["By chart type", "By difficulty", "By question type"]):
            acc = (df.groupby(key)["correct"].mean() * 100).round(0)
            col.subheader(title)
            col.bar_chart(acc)
        wrong = df[~df["correct"]]
        st.subheader(f"Where the model failed ({len(wrong)})")
        if wrong.empty:
            st.write("No mistakes in this run.")
        for _, r in wrong.iterrows():
            with st.expander(f"{r['id']}  |  {r['chart_type']}/{r['difficulty']}/{r['qtype']}"):
                a, b = st.columns(2)
                a.image(r["image"], use_container_width=True)
                b.write(f"**Question:** {r['question']}")
                b.write(f"**Verified answer:** {r['answer']}")
                b.write(f"**Model said:** {r['model_reply']}")

# ---------------- Tab 3: method ----------------
with tab3:
    st.markdown("""
**How reference answers are established**
1. Each chart is drawn *from* a data dictionary, so the answer is a deterministic function of that data (`solve()`).
2. No AI model is used to create or check answers, so they are independent of the model being evaluated.
3. All values are distinct multiples of 5: no ties, every gap is at least 5 units.
4. Hard charts have gridlines every 5 units; hard pie charts only ask ordinal questions (largest / smallest).
5. `validate()` recomputes every answer, checks uniqueness and that the image exists.
""")