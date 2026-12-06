"""
Evaluate a multimodal model (Gemini) on the generated chart tasks.

Setup (PowerShell):
    pip install requests
    $env:GEMINI_API_KEY="your_key_here"
    $env:GEMINI_MODEL="model_name"          # optional; list with: python eval.py models
Run:
    python eval.py            # all tasks (resumes automatically if stopped)
    python eval.py 10         # only first 10 (quick test)
"""
import base64, json, os, re, sys, time
from collections import defaultdict
import requests

MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
API_KEY = os.environ.get("GEMINI_API_KEY", "")
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
TASKS = "visual_tasks/tasks.jsonl"
RESULTS = "visual_tasks/results.jsonl"
SLEEP = 5  # seconds between calls (free tier rate limit)

PROMPT = ("Look at the chart image and answer the question.\n"
          "Reply with ONLY the final answer: either a category/label name exactly as written "
          "on the chart, or a single number. No explanation.\n\nQuestion: ")


def ask(image_path, question):
    """Returns the model reply, or None if the API stayed unavailable (task is skipped, not scored)."""
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    body = {"contents": [{"parts": [
        {"inline_data": {"mime_type": "image/png", "data": b64}},
        {"text": PROMPT + question}]}],
        "generationConfig": {"temperature": 0}}
    for attempt in range(8):
        wait = min(10 * (attempt + 1), 60)
        try:
            r = requests.post(URL, params={"key": API_KEY}, json=body, timeout=120)
        except requests.exceptions.RequestException as e:
            print(f"   network/timeout ({type(e).__name__}), retry {attempt + 1}/8 ...")
            time.sleep(5); continue
        if r.status_code in (429, 500, 502, 503, 504):
            print(f"   server busy ({r.status_code}), waiting {wait}s, retry {attempt + 1}/8 ...")
            time.sleep(wait); continue
        if not r.ok:
            sys.exit(f"API error {r.status_code}: {r.text[:300]}\n(Check model name: python eval.py models)")
        try:
            return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError):
            return ""
    return None


def is_correct(task, reply):
    ans = task["answer"]
    if isinstance(ans, (int, float)):
        m = re.search(r"-?\d+(?:\.\d+)?", reply.replace(",", ""))
        return bool(m) and abs(float(m.group()) - ans) < 1e-9
    found = [k for k in task["data"] if k.lower() in reply.lower()]
    return found == [ans]


def summarize(results):
    lines = []
    total = len(results)
    ok = sum(r["correct"] for r in results)
    lines.append(f"Model: {MODEL}\nOverall: {ok}/{total} = {100 * ok / max(total, 1):.1f}%\n")
    for key in ("chart_type", "difficulty", "qtype"):
        g = defaultdict(lambda: [0, 0])
        for r in results:
            g[r[key]][0] += r["correct"]; g[r[key]][1] += 1
        lines.append(f"By {key}:")
        for k, (c, n) in sorted(g.items()):
            lines.append(f"  {k:<14} {c}/{n} = {100 * c / n:.0f}%")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    if not API_KEY:
        sys.exit("Set GEMINI_API_KEY first (see top of file).")
    if len(sys.argv) > 1 and sys.argv[1] == "models":
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                         params={"key": API_KEY, "pageSize": 100}, timeout=30)
        for m in r.json().get("models", []):
            if "generateContent" in m.get("supportedGenerationMethods", []):
                print(m["name"].replace("models/", ""))
        sys.exit()
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    tasks = [json.loads(l) for l in open(TASKS)]
    if limit:
        tasks = tasks[:limit]
    # resume: keep earlier results for this model, skip tasks already done
    all_rows = []
    if os.path.exists(RESULTS):
        all_rows = [json.loads(l) for l in open(RESULTS) if l.strip()]
    others = [r for r in all_rows if r.get("model") != MODEL]   # other models' results are kept
    results = [r for r in all_rows if r.get("model") == MODEL]
    done = {r["id"] for r in results}
    skipped = []
    for i, t in enumerate(tasks, 1):
        if t["id"] in done:
            continue
        reply = ask(t["image"], t["question"])
        if reply is None:
            print(f"[{i}/{len(tasks)}] {t['id']} SKIPPED (server unavailable) - re-run later")
            skipped.append(t["id"]); continue
        t["model"] = MODEL
        t["model_reply"] = reply
        t["correct"] = is_correct(t, reply)
        results.append(t)
        with open(RESULTS, "w") as f:  # save after every task
            for r in others + results:
                f.write(json.dumps(r) + "\n")
        print(f"[{i}/{len(tasks)}] {t['id']} {t['chart_type']}/{t['difficulty']}/{t['qtype']} "
              f"expected={t['answer']!r} got={reply!r} -> {'OK' if t['correct'] else 'WRONG'}")
        time.sleep(SLEEP)
    summary = summarize(results)
    open("visual_tasks/summary.txt", "w").write(summary)
    print("\n" + summary)
    if skipped:
        print(f"{len(skipped)} tasks skipped (server busy). Run `python eval.py` again to finish them.")