# Healthcare RAG with Context Engineering & Validation

> A minimal, end-to-end **Retrieval-Augmented Generation** system that answers
> healthcare questions **strictly from a small document corpus**, with a
> two-layer **validation pipeline** that catches hallucinations.
>
> ~200 lines of Python · 5 reference docs · FastAPI · Gemini 2.5 Flash ·
> No vector DB, no agent framework, no extra infra.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.11x-009688)](https://fastapi.tiangolo.com/)
[![Gemini](https://img.shields.io/badge/Gemini-2.5%20Flash-orange)](https://ai.google.dev/)
[![License](https://img.shields.io/badge/license-MIT-green)](#license)

---

## TL;DR — What this demonstrates

LLMs answering medical questions from parametric memory hallucinate
confidently: wrong dosages, invented citations, mixed-up conditions.

This repo shows the **simplest credible defense**:

1. **Restrict the model's context** to retrieved evidence only.
2. **Force citations** (`[N]`) so every claim is verifiable.
3. **Validate twice** — deterministic citation regex + LLM-as-judge.
4. **Abstain** when retrieval finds nothing → the LLM is never called.

The "capital of France" example below proves point 4: an out-of-corpus query
returns a structured abstention with **zero generation cost**.

---

## Live proof — Playwright screenshots

Each PNG below is a full-page capture of the running app against the live
Gemini API. The badge color is the validator's verdict.

| Scenario | Validator | Preview |
| -------- | --------- | ------- |
| Risk factors for type 2 diabetes | 🟢 grounded | [![diabetes](screenshots/02_diabetes_risk.png)](screenshots/02_diabetes_risk.png) |
| LDL vs HDL + optimal levels | 🟢 grounded | [![ldl-hdl](screenshots/03_cholesterol_ldl_hdl.png)](screenshots/03_cholesterol_ldl_hdl.png) |
| Stage 2 hypertension threshold | 🟢 grounded | [![bp](screenshots/04_hypertension_stage2.png)](screenshots/04_hypertension_stage2.png) |
| First-line asthma quick relief | 🟢 grounded | [![asthma](screenshots/05_asthma_quick_relief.png)](screenshots/05_asthma_quick_relief.png) |
| Severe COVID-19 hospital treatment | 🟢 grounded | [![covid](screenshots/06_covid_severe.png)](screenshots/06_covid_severe.png) |
| **Out-of-scope: "capital of France?"** | 🟠 abstained | [![oos](screenshots/07_out_of_scope.png)](screenshots/07_out_of_scope.png) |

Regenerate any time with:

```bash
uvicorn app:app --port 8765 &
pip install playwright && python -m playwright install chromium
python scripts/capture_screenshots.py
```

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

| Layer        | Choice                          | Why                                                |
| ------------ | ------------------------------- | -------------------------------------------------- |
| API          | **FastAPI + Uvicorn**           | Async, auto-generated OpenAPI docs at `/docs`     |
| Corpus       | 5 markdown files (`docs/`)      | Diabetes, hypertension, asthma, COVID-19, cholesterol |
| Chunking     | Paragraph split                 | Transparent and debuggable                         |
| Retrieval    | **TF-IDF (1–2 grams) + cosine** | No model download; deterministic; explainable      |
| Generation   | **Gemini 2.5 Flash**            | Fast, cheap, free-tier-friendly                    |
| Validation   | Citation regex + LLM-as-judge   | Two-layer grounding guarantee                      |
| UI           | One HTML file                   | No build step                                      |

---

## Project layout

```
healthcare-rag-context-engineering/
├── app.py                          # FastAPI + RAG + validator
├── docs/                           # 5 healthcare reference docs (.md)
│   ├── asthma.md
│   ├── cholesterol.md
│   ├── covid19.md
│   ├── diabetes.md
│   └── hypertension.md
├── examples/                       # Sample API responses (live captures)
├── screenshots/                    # Playwright proof-of-test screenshots
├── scripts/capture_screenshots.py  # Reproducible screenshot script
├── static/index.html               # Demo UI
├── slides.html                     # 10-slide self-contained deck
├── requirements.txt
├── .env.example                    # Template — copy to .env
└── README.md
```

---

## Installation

### 1. Clone

```bash
git clone https://github.com/suryapa1/healthcare-rag-context-engineering.git
cd healthcare-rag-context-engineering
```

### 2. Python environment (3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Get a Gemini API key (free)

1. Open **https://aistudio.google.com/app/apikey**
2. Click **Create API key** → copy the value (starts with `AIza…`).
3. Free tier on `gemini-2.5-flash` is ~15 requests/min — plenty for this demo.

### 4. Configure `.env`

```bash
cp .env.example .env
# Edit .env and paste your key into GEMINI_API_KEY
```

`.env` template (this file is **gitignored** — never commit it):

```bash
GEMINI_API_KEY=YOUR_KEY_HERE
GEMINI_MODEL=gemini-2.5-flash
TOP_K=4
SIM_THRESHOLD=0.05
```

> ⚠️ If a key is ever committed by mistake, **rotate it immediately** at the
> AI Studio link above.

### 5. Run

```bash
uvicorn app:app --reload --port 8000
```

| Endpoint                  | URL                          |
| ------------------------- | ---------------------------- |
| Demo UI                   | http://localhost:8000        |
| OpenAPI / Swagger console | http://localhost:8000/docs   |
| Health check              | http://localhost:8000/health |

---

## API

### `POST /ask`

**Request**

```json
{ "question": "What are the major risk factors for type 2 diabetes?" }
```

**Response (truncated)**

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

Full JSON for each scenario lives in [`examples/`](./examples).

### `GET /health`

```json
{ "status": "ok", "chunks": 25, "model": "gemini-2.5-flash" }
```

---

## How "context engineering" shows up in the code

Context engineering = **shape the input so the desired behavior becomes the
path of least resistance**. Three concrete moves in `app.py`:

### 1. Retrieval scoping (`retrieve` function)

Only top-K chunks above a similarity threshold reach the prompt. If
nothing clears the threshold, the API returns a canned abstention **without
calling the LLM**.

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

QUESTION: {user question}
```

- **Numbered sources** turn each chunk into a citable handle.
- **Exact abstention string** makes "I don't know" detectable by the API.
- **Format constraint** (plain text, 2–5 sentences) keeps validation tractable.

### 3. Two-layer validation

| Layer | Type                  | What it catches                              | Cost      |
| ----- | --------------------- | -------------------------------------------- | --------- |
| 1     | Regex citation check  | Invented or off-by-one citations             | ~0        |
| 2     | LLM-as-judge          | Semantically unsupported claims              | 1 LLM call |

The judge call uses `response_mime_type="application/json"` so the output is
guaranteed parseable — no "the model added a friendly preamble" failure mode.

---

## Scaling tradeoffs

| Swap                                       | Effort        | Tradeoff                                    |
| ------------------------------------------ | ------------- | ------------------------------------------- |
| TF-IDF → `sentence-transformers`           | 1 line        | Better semantic recall · ~90 MB download    |
| Gemini → OpenAI / Claude / local Llama     | ~5 lines      | Same contract; different latency/cost       |
| In-memory matrix → Chroma / FAISS          | ~30 lines     | Persists; supports millions of docs         |
| LLM-as-judge → fact-extract + NLI          | ~50 lines     | Removes the 2nd LLM call; needs a model     |
| Add reranker (Cohere / cross-encoder)      | ~20 lines     | Better top-K precision; one extra call      |

---

## Slide deck

Open [`slides.html`](./slides.html) in any browser for a 10-slide deck. No
build step. Use ←/→ or space to navigate.

---

## Interview talking points

- **TF-IDF over embeddings, on purpose.** Retrieval reasoning fits on one
  slide. Embeddings are a one-line import swap when the corpus grows.
- **Validation is two-pronged** because LLM-as-judge can lie about itself.
  The deterministic citation check is the safety net.
- **Abstention is a first-class outcome**, not an error path. The prompt
  enforces the exact abstention string so the API can detect it without
  parsing.
- **"Capital of France" never reaches the LLM.** The retrieval threshold is
  a cost-and-safety gate before any generation happens.

---

## Security notes

- `.env` is in `.gitignore`; the repo contains **zero** API keys.
- If you fork & deploy, set `GEMINI_API_KEY` via your platform's secrets
  manager (not in code, not in CI logs).
- Public corpus only — never put PHI/PII in `docs/` without proper
  compliance review.

---

## License

MIT — use freely.
