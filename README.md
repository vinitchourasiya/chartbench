# ChartBench: Verified Chart-Reading Tasks for Frontier Multimodal AI
Innodata AI Hackathon 2026, Track 2: Visual Task Factory

## 1. Problem and application
AI systems are increasingly used to read business dashboards, hospital reports, sales sheets and
crop/traffic statistics. In these settings a single misread bar or a wrong "highest / change / total"
leads to a wrong decision. We need a reliable way to test whether a multimodal model can really
*read a chart*, not just describe it.

**Chosen image family:** synthetic bar, line and pie charts (business / health / web / agriculture data).
**Visual skills tested:** locating extremes, ranking, reading exact values, arithmetic over values
(sum, difference, change over time), and counting trend steps.

## 2. Task format
Each task in `visual_tasks/tasks.jsonl` has:
`id, image, chart_type, difficulty, question, answer, qtype, params, data`

* **easy**: values are printed on the chart.
* **hard**: no value labels; the model must read the axis and gridlines (every 5 units).

## 3. How reference answers are established and validated
1. The chart is *drawn from* a data dictionary, so the answer is computed directly from that data
   by a deterministic function (`solve()`), never by any AI model.
2. All values in a chart are distinct multiples of 5, so there are no ties and every gap is at least 5
   (the answer is unambiguous and visually resolvable with gridlines).
3. `validate()` independently recomputes every answer from the stored data, checks uniqueness
   and that the image exists. Result on the shipped set: **60 / 60 valid**.
4. Pie charts in hard mode only ask ordinal questions (largest / smallest slice), because exact values
   cannot be read from a pie without labels, so every task has sufficient image evidence.
5. Because answers come from the generating data, they are independent of the model being evaluated.

## 4. Generation strategy (reusable)
`generate_tasks.py` is one reusable strategy: pick a domain -> sample distinct values -> draw chart
(easy/hard rendering) -> sample a question type valid for that chart -> compute the answer -> validate.
New chart types, domains or question types are added by extending `draw()`, `DOMAINS` and `solve()`.

## 5. Evaluating a model
```
pip install -r requirements.txt
python generate_tasks.py 60            # builds visual_tasks/ (images + tasks.jsonl) and validates
# PowerShell:  $env:GEMINI_API_KEY="..."; $env:GEMINI_MODEL="..."
python eval.py                         # sends each task to a Gemini model and scores it
```
`eval.py` saves per-task results (`results.jsonl`, resumable) and an accuracy breakdown by chart type,
difficulty and question type (`summary.txt`) to expose strengths and weaknesses.

## 5b. Demo app
```
streamlit run app.py
```
Tab 1 generates and validates new tasks and lets you browse them; tab 2 shows model accuracy by chart type,
difficulty and question type, with every mistake listed; tab 3 explains the validation method.

## 6. Results (preliminary)
Model evaluated: `gemini-3.6-flash` through the Google Gemini API (free tier). Because the free tier returned
rate-limit and overload errors (HTTP 429 / 503), this run covers the **first 11 of the 60 tasks**. The evaluator is
resumable, so `python eval.py` completes the rest when the API allows.

| Slice | Correct |
|---|---|
| **Overall** | **10 / 11 (90.9%)** |
| Bar charts | 6 / 6 |
| Line charts | 3 / 3 |
| Pie charts | 1 / 2 |
| Easy (values printed) | 6 / 6 |
| Hard (gridlines only) | 4 / 5 |

**Observed failure:** `task_003`, a hard pie chart without value labels. The question asked for the largest slice;
the reference answer (computed from the chart data) was *Referral*, the model answered *Social*.
Comparing slice sizes without numeric labels was the only error in this small sample, so it is the first case
we would stress with more tasks. With only 11 tasks these numbers are indicative, not statistically conclusive.

Per-task results: `visual_tasks/results.jsonl`. Summary: `visual_tasks/summary.txt`. The demo app (tab 2) shows
these results and every mistake with its image.

## 7. Limitations and next steps
* Synthetic matplotlib style only; real-world charts have more visual variety.
* Add harder families: stacked bars, dual-axis lines, close values, many categories, rotated labels.
* Evaluate several frontier models and compare error patterns.