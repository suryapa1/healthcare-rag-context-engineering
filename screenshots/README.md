# Test Evidence — Playwright Screenshots

These screenshots are automatically captured by
[`scripts/capture_screenshots.py`](../scripts/capture_screenshots.py) against
the live local app (`uvicorn app:app --port 8765`). Each one is a full-page
snapshot taken at 2× DPR after the API call completes and the UI renders.

## How to reproduce

```bash
# 1. start the app
uvicorn app:app --port 8765 &

# 2. (one-time) install playwright + browser
pip install playwright && python -m playwright install chromium

# 3. capture
python scripts/capture_screenshots.py
```

## Scenarios captured

| # | File                          | Question                                                 | Expected badge |
| - | ----------------------------- | -------------------------------------------------------- | -------------- |
| 1 | `01_landing.png`              | (empty UI — landing page)                                | —              |
| 2 | `02_diabetes_risk.png`        | What are the major risk factors for type 2 diabetes?     | 🟢 grounded    |
| 3 | `03_cholesterol_ldl_hdl.png`  | Difference between LDL and HDL? Optimal levels?          | 🟢 grounded    |
| 4 | `04_hypertension_stage2.png`  | What BP reading defines stage 2 hypertension?            | 🟢 grounded    |
| 5 | `05_asthma_quick_relief.png`  | First-line medications for asthma quick relief?          | 🟢 grounded    |
| 6 | `06_covid_severe.png`         | How is severe COVID-19 treated in hospitalized patients? | 🟢 grounded    |
| 7 | `07_out_of_scope.png`         | What is the capital of France?                           | 🟠 abstained   |

## Why this matters

- **Scenarios 2–6** show the system answering five different healthcare
  questions with citations, retrieved sources, and `grounded: true` from the
  LLM-as-judge validator.
- **Scenario 7** shows the system **refusing** to answer an out-of-corpus
  question — no sources retrieved, no LLM call made for generation, badge
  flips to amber.

All screenshots are deterministic re-runs against live Gemini API; the badge
state, citation indices, and retrieved-source list are real outputs of the
running pipeline at capture time.
