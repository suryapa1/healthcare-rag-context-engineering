# Healthcare RAG with Context Engineering & Validation

A minimal, end-to-end **Retrieval-Augmented Generation** system that answers
healthcare questions **strictly from a small document corpus**, with a
two-layer **validation pipeline** to catch hallucinations.

> Designed for an interview walkthrough: ~200 lines of Python, one HTML page,
> 5 reference documents, zero external infrastructure. The whole stack runs
> locally with one `pip install` and one API key.

---

## Why this exists

LLMs answering medical questions from parametric memory are dangerous: they
hallucinate confidently, mix up dosages, invent citations. This project shows
the **simplest credible defense**:

1. **Restrict the model's context** to retrieved evidence.
2. **Force citations** so claims become verifiable.
3. **Validate every answer twice** — once deterministically, once with an LLM
   judge — before returning it.

---

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Question   │───▶│  TF-IDF      │───▶│  Context     │───▶│   Gemini     │
│             │    │  Retriever   │    │  Engineering │    │  Generator   │
└─────────────┘    └──────────────┘    │   (prompt)   │    └──────┬───────┘
                          │            └──────────────┘           │
                          │                                       ▼
                          │           ┌──────────────────────────────────┐
                          │           │  Layer 1: Citation Check (regex) │
                          │           └─────────────┬────────────────────┘
                          │                         ▼
                          │           ┌──────────────────────────────────┐
                          └──────────▶│  Layer 2: LLM-as-Judge           │
                                      │  (Gemini JSON mode)              │
                                      └─────────────┬────────────────────┘
                                                    ▼
                                      ┌──────────────────────────────────┐
                                      │  Answer + Sources + Validation   │
                                      └──────────────────────────────────┘
```

---

## Stack

| Layer        | Choice                          | Why                                        |
| ------------ | ------------------------------- | ------------------------------------------ |
| API          | **FastAPI + Uvicorn**           | Async, free OpenAPI docs at `/docs`        |
| Corpus       | 5 markdown files (`docs/`)      | Diabetes, hypertension, asthma, COVID-19, cholesterol |
| Chunking     | Paragraph split                 | Transparent; easy to debug                 |
| Retrieval    | **TF-IDF (1-2 grams) + cosine** | No model download; deterministic           |
| Generation   | **Gemini 2.5 Flash**            | Fast, cheap, free-tier-friendly            |
| Validation   | Citation regex + LLM-as-judge   | Two-layer grounding guarantee              |
| Frontend     | One HTML file                   | No build step                              |

---

## Project layout

```
healthcare-rag/
├── app.py                # FastAPI + RAG + validator
├── docs/                 # 5 healthcare reference docs (.md)
│   ├── asthma.md
│   ├── cholesterol.md
│   ├── covid19.md
│   ├── diabetes.md
│   └── hypertension.md
├── examples/             # Sample API responses (committed for reference)
├── static/index.html     # Demo UI with example questions
├── slides.html           # Self-contained presentation deck
├── requirements.txt
├── .env.example          # Template — copy to .env
└── README.md
```

---

## Installation

### 1. Clone

```bash
git clone https://github.com/<your-user>/healthcare-rag-context-engineering.git
cd healthcare-rag-context-engineering
```

### 2. Python environment

Requires **Python 3.10+**.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Get a Gemini API key

Go to **https://aistudio.google.com/app/apikey**, click **Create API key**,
and copy the value (it starts with `AIza...`). The free tier is plenty for this
demo — about 15 requests per minute on `gemini-2.5-flash`.

### 4. Configure `.env`

```bash
cp .env.example .env
# then edit .env and paste your key
```

`.env` contents:

```bash
GEMINI_API_KEY=AIza...your-key-here...
GEMINI_MODEL=gemini-2.5-flash
TOP_K=4
SIM_THRESHOLD=0.05
```

> **Never commit `.env`.** It is already excluded by `.gitignore`. If you
> accidentally commit a key, **rotate it immediately** at the AI Studio link
> above.

### 5. Run

```bash
uvicorn app:app --reload --port 8000
```

- UI:           http://localhost:8000
- OpenAPI docs: http://localhost:8000/docs
- Health:       http://localhost:8000/health

---

## API

### `POST /ask`

**Request**

```json
{ "question": "What are the major risk factors for type 2 diabetes?" }
```

**Response**

```json
{
  "question": "...",
  "answer": "Major risk factors include ... [1]",
  "sources": [
    { "id": "diabetes#p2", "source": "diabetes", "score": 0.305, "snippet": "..." }
  ],
  "validation": {
    "grounded": true,
    "unsupported_claims": [],
    "reasoning": "All claims supported by source [1]."
  },
  "citation_check": { "cited": [1], "all_valid": true },
  "abstained": false
}
```

### `GET /health`

Returns chunk count and active model.

---

## Sample requests & responses

Full JSON output for each example lives in [`examples/`](./examples). Summaries:

### Example 1 — In-corpus, fully grounded

```bash
curl -X POST http://localhost:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question":"What are the major risk factors for type 2 diabetes?"}'
```

> **Answer:** *"Major risk factors for type 2 diabetes include being overweight
> or obese, physical inactivity, and a family history of diabetes [1]. Age over
> 45, a history of gestational diabetes, and certain ethnic backgrounds such as
> African American, Hispanic, Native American, and Asian American populations
> also increase risk [1]. Additionally, high blood pressure and abnormal
> cholesterol levels significantly increase the risk of developing type 2
> diabetes [1]."*
>
> - **Top source:** `diabetes#p2` (cosine 0.305)
> - **Validation:** `grounded: true`, no unsupported claims
> - **Citations:** `[1]` — valid

### Example 2 — Cross-paragraph synthesis

```bash
curl -X POST http://localhost:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question":"What is the difference between LDL and HDL cholesterol and what are optimal levels?"}'
```

> **Answer:** *"Low-density lipoprotein (LDL) is often called 'bad' cholesterol
> because high levels lead to a buildup of plaque in the arteries [1].
> High-density lipoprotein (HDL) is called 'good' cholesterol because it
> carries cholesterol back to the liver for removal [1]. Optimal levels for
> LDL are below 100 mg/dL, and for HDL, they are 60 mg/dL or higher [1]..."*
>
> - **Top source:** `cholesterol#p1` (cosine 0.347)
> - **Validation:** `grounded: true`
> - **Citations:** `[1]` — valid

### Example 3 — Specific clinical threshold

```bash
curl -X POST http://localhost:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question":"What blood pressure reading defines stage 2 hypertension?"}'
```

> **Answer:** *"Stage 2 hypertension is defined as a systolic blood pressure
> reading of 140 or higher, or a diastolic blood pressure reading of 90 or
> higher [1]..."*
>
> - **Top source:** `hypertension#p0` (cosine 0.416)
> - **Validation:** `grounded: true`

### Example 4 — Out-of-scope (abstention)

```bash
curl -X POST http://localhost:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question":"What is the capital of France?"}'
```

> **Answer:** *"I don't have enough evidence in the provided sources to answer
> this question."*
>
> - **Sources:** `[]` (nothing cleared the similarity threshold)
> - **Behavior:** API short-circuits — **never calls Gemini** for this query
> - **`abstained: true`**

This is the punchline. The system saves money **and** can't hallucinate when
the corpus has no relevant evidence.

---

## How "context engineering" shows up in the code

Context engineering = **shaping the model's input so the desired behavior
becomes the path of least resistance**. Three concrete moves in `app.py`:

### 1. Retrieval scoping (`retrieve` function)

Only the top-K chunks above a similarity threshold reach the prompt. If
nothing clears the threshold, the API returns the canned abstention **without
calling the LLM** — see Example 4 above.

### 2. Structured prompt (`GENERATION_PROMPT`)

```text
STRICT RULES:
1. Answer ONLY using facts that appear in the numbered SOURCES below.
2. Cite the source number after every factual claim, like "...statins lower LDL [3]."
3. If the SOURCES do not contain enough information, respond exactly with:
   "I don't have enough evidence in the provided sources to answer this question."
4. Do NOT use any outside medical knowledge. Do NOT speculate.
5. Keep the answer to 2-5 sentences, plain text, no markdown.

SOURCES:
[1] (diabetes) Major risk factors include being overweight or obese...
[2] (diabetes) Common symptoms of type 2 diabetes include...
[3] (cholesterol) ...

QUESTION: What are the major risk factors for type 2 diabetes?
```

Three things this prompt enforces:

- **Numbered sources** turn each chunk into a citable handle.
- **Exact abstention string** makes "I don't know" detectable by the API
  without parsing.
- **Format constraint** (plain text, 2-5 sentences) makes downstream
  validation tractable.

### 3. Two-layer validation

| Layer | Type           | What it catches                                    | Cost  |
| ----- | -------------- | -------------------------------------------------- | ----- |
| 1     | Regex citation check | Citations to chunks that don't exist        | ~0    |
| 2     | LLM-as-judge (JSON mode) | Semantically unsupported claims         | 1 LLM call |

The LLM judge is forced into `response_mime_type="application/json"` so the
output is guaranteed parseable — no "the model added a friendly preamble"
failure mode.

---

## What changes when you swap pieces out

| Swap                                       | Effort        | Tradeoff                                    |
| ------------------------------------------ | ------------- | ------------------------------------------- |
| TF-IDF → `sentence-transformers`           | 1 line        | Better semantic recall; ~90 MB download     |
| Gemini → OpenAI / Claude / local Llama     | ~5 lines      | Same API contract; different latency/cost   |
| In-memory matrix → Chroma / FAISS          | ~30 lines     | Persists across restarts; bigger corpus     |
| LLM-as-judge → fact-extraction + NLI       | ~50 lines     | Removes the second LLM call; needs a model  |

---

## Talking points for the interview

- **TF-IDF over embeddings, on purpose.** I can show the retrieval reasoning
  on a slide. Swapping to embeddings is one import.
- **Validation is two-pronged because LLM-as-judge can lie about itself.** The
  deterministic citation check is the safety net.
- **Abstention is a first-class outcome, not an error path.** The prompt
  enforces the exact abstention string so the API can detect it without
  parsing.
- **The "capital of France" example never reaches the LLM.** Retrieval threshold
  acts as a cost-and-safety gate before any generation happens.

---

## Proof it runs — Playwright screenshots

Seven full-page screenshots in [`screenshots/`](./screenshots) are captured
automatically by [`scripts/capture_screenshots.py`](./scripts/capture_screenshots.py)
against the live local app. Each scenario shows the question, the model's
answer with `[N]` citations, retrieved sources with cosine scores, and both
validation panels.

| Scenario | Screenshot |
| -------- | ---------- |
| Grounded answer — diabetes risk factors | [`02_diabetes_risk.png`](./screenshots/02_diabetes_risk.png) |
| Grounded answer — LDL vs HDL            | [`03_cholesterol_ldl_hdl.png`](./screenshots/03_cholesterol_ldl_hdl.png) |
| Grounded answer — stage 2 hypertension  | [`04_hypertension_stage2.png`](./screenshots/04_hypertension_stage2.png) |
| Grounded answer — asthma quick relief   | [`05_asthma_quick_relief.png`](./screenshots/05_asthma_quick_relief.png) |
| Grounded answer — severe COVID-19 treatment | [`06_covid_severe.png`](./screenshots/06_covid_severe.png) |
| **Abstention** — out-of-scope question  | [`07_out_of_scope.png`](./screenshots/07_out_of_scope.png) |

Reproduce them yourself:

```bash
uvicorn app:app --port 8765 &
pip install playwright && python -m playwright install chromium
python scripts/capture_screenshots.py
```

## Slide deck

Open [`slides.html`](./slides.html) in any browser for a 10-slide deck
covering the same material. No build step.

---

## License

MIT — use freely.
