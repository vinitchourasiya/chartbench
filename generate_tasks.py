"""
ChartBench: synthetic chart-reading task generator (Innodata Visual Task Factory).

Every answer is computed from the data used to DRAW the chart, never from a model.
Run:  python generate_tasks.py 60      # makes 60 tasks in ./visual_tasks
"""
import json, os, random, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

OUT = "visual_tasks"
DOMAINS = [
    ("Monthly sales by product (INR thousand)", ["Phones", "Laptops", "Tablets", "Watches", "Earbuds", "Cameras"]),
    ("Hospital visits by department (per week)", ["ER", "Cardio", "Ortho", "Pedia", "Neuro", "Derma"]),
    ("Website traffic by source (thousand visits)", ["Search", "Social", "Email", "Direct", "Ads", "Referral"]),
    ("Crop yield by state (quintal/acre)", ["Punjab", "MP", "UP", "Bihar", "Gujarat", "Assam"]),
]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]


def distinct_vals(n):
    # multiples of 5, all distinct -> no ties, every gap >= 5
    return random.sample(range(10, 100, 5), n)


# ---------- chart drawing ----------
def draw(chart, title, labels, vals, easy, path):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=110)
    if chart == "bar":
        bars = ax.bar(labels, vals, color="#4C78A8")
        if easy:
            ax.bar_label(bars, padding=2)
        else:
            ax.yaxis.set_major_locator(MultipleLocator(5)); ax.grid(axis="y", alpha=.4)
        ax.set_ylim(0, 105)
    elif chart == "line":
        ax.plot(labels, vals, marker="o", color="#F58518")
        if easy:
            for x, y in zip(labels, vals):
                ax.annotate(str(y), (x, y), textcoords="offset points", xytext=(0, 6), ha="center")
        else:
            ax.yaxis.set_major_locator(MultipleLocator(5)); ax.grid(alpha=.4)
        ax.set_ylim(0, 110)
    else:  # pie
        fmt = (lambda p: f"{p * sum(vals) / 100:.0f}") if easy else None
        ax.pie(vals, labels=labels, autopct=fmt, startangle=90)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------- question + answer (computed from data) ----------
def solve(data, qtype, p):
    items = list(data.items())
    vals = [v for _, v in items]
    srt = sorted(items, key=lambda kv: kv[1], reverse=True)
    if qtype == "argmax": return srt[0][0]
    if qtype == "argmin": return srt[-1][0]
    if qtype == "second": return srt[1][0]
    if qtype == "diff_max_min": return srt[0][1] - srt[-1][1]
    if qtype == "value": return data[p["a"]]
    if qtype == "sum2": return data[p["a"]] + data[p["b"]]
    if qtype == "change": return vals[-1] - vals[0]
    if qtype == "n_increases": return sum(1 for i in range(1, len(vals)) if vals[i] > vals[i - 1])
    raise ValueError(qtype)


def make_question(chart, labels, easy):
    a, b = random.sample(labels, 2)
    if chart == "bar":
        pool = [("argmax", "Which category has the highest value?", {}),
                ("second", "Which category has the second-highest value?", {}),
                ("diff_max_min", "By how much does the highest value exceed the lowest value?", {}),
                ("value", f"What is the value of {a}?", {"a": a}),
                ("sum2", f"What is the combined value of {a} and {b}?", {"a": a, "b": b})]
    elif chart == "line":
        pool = [("argmax", "At which point on the x-axis is the value highest?", {}),
                ("change", "By how much did the value change from the first point to the last point? (negative if it decreased)", {}),
                ("n_increases", "At how many points is the value higher than at the previous point?", {})]
    else:
        pool = [("argmax", "Which slice is the largest?", {}), ("argmin", "Which slice is the smallest?", {})]
        if easy:
            pool.append(("value", f"What number is shown for {a}?", {"a": a}))
    return random.choice(pool)


def generate(n):
    os.makedirs(OUT, exist_ok=True)
    tasks = []
    for i in range(n):
        chart = ["bar", "bar", "line", "pie"][i % 4]
        easy = (i % 2 == 0)
        if chart == "line":
            title, _ = random.choice(DOMAINS)
            labels = MONTHS[: random.randint(5, 8)]
        else:
            title, cats = random.choice(DOMAINS)
            labels = random.sample(cats, random.randint(4, 6))
        vals = distinct_vals(len(labels))
        data = dict(zip(labels, vals))
        qtype, q, p = make_question(chart, labels, easy)
        ans = solve(data, qtype, p)
        img = f"{OUT}/task_{i:03d}.png"
        draw(chart, title, labels, vals, easy, img)
        tasks.append({"id": f"task_{i:03d}", "image": img, "chart_type": chart,
                      "difficulty": "easy" if easy else "hard", "question": q,
                      "answer": ans, "qtype": qtype, "params": p, "data": data})
    with open(f"{OUT}/tasks.jsonl", "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    return tasks


# ---------- validation: recompute from stored data, check uniqueness ----------
def validate(path=f"{OUT}/tasks.jsonl"):
    ok = bad = 0
    for line in open(path):
        t = json.loads(line)
        again = solve(t["data"], t["qtype"], t["params"])
        unique = len(set(t["data"].values())) == len(t["data"])  # no ties
        exists = os.path.exists(t["image"])
        if again == t["answer"] and unique and exists:
            ok += 1
        else:
            bad += 1
            print("INVALID:", t["id"])
    print(f"validated: {ok} ok, {bad} bad")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    random.seed(42)
    generate(n)
    validate()