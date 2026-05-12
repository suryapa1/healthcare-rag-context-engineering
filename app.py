"""Healthcare RAG with strict grounding validation.

Pipeline:
  1. RETRIEVE: TF-IDF + cosine similarity over paragraph chunks
  2. CONTEXT ENGINEER: structured prompt forcing citation + abstention
  3. GENERATE: Gemini 1.5 Flash, citing [N] for each claim
  4. VALIDATE: (a) citation check, (b) LLM-judge grounding check
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

API_KEY = os.environ["GEMINI_API_KEY"]
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TOP_K = int(os.getenv("TOP_K", "4"))
SIM_THRESHOLD = float(os.getenv("SIM_THRESHOLD", "0.05"))

CLIENT = genai.Client(api_key=API_KEY)
GEN_CONFIG = types.GenerateContentConfig(temperature=0.1, max_output_tokens=512)
VALIDATOR_CONFIG = types.GenerateContentConfig(
    temperature=0.0,
    max_output_tokens=800,
    response_mime_type="application/json",
)


# ---------- Indexing ----------

def load_chunks() -> list[dict]:
    """Split each doc into paragraph chunks. Short paragraphs are merged in."""
    chunks: list[dict] = []
    for md in sorted((ROOT / "docs").glob("*.md")):
        text = md.read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        # Drop the title line if it's a single short heading
        paragraphs = [p for p in paragraphs if not (p.startswith("#") and len(p) < 80)]
        for idx, para in enumerate(paragraphs):
            if len(para) < 40:
                continue
            chunks.append({
                "id": f"{md.stem}#p{idx}",
                "source": md.stem,
                "text": para,
            })
    return chunks


CHUNKS = load_chunks()
VECTORIZER = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
CHUNK_MATRIX = VECTORIZER.fit_transform([c["text"] for c in CHUNKS])


def retrieve(query: str, k: int = TOP_K) -> list[dict]:
    q_vec = VECTORIZER.transform([query])
    sims = cosine_similarity(q_vec, CHUNK_MATRIX)[0]
    order = sims.argsort()[::-1]
    out: list[dict] = []
    for i in order[:k]:
        score = float(sims[i])
        if score < SIM_THRESHOLD:
            continue
        out.append({**CHUNKS[i], "score": round(score, 4)})
    return out


# ---------- Context engineering ----------

GENERATION_PROMPT = """You are a careful healthcare information assistant.

STRICT RULES:
1. Answer ONLY using facts that appear in the numbered SOURCES below.
2. Cite the source number after every factual claim, like this: "...statins lower LDL [3]."
3. If the SOURCES do not contain enough information to answer, respond exactly with:
   "I don't have enough evidence in the provided sources to answer this question."
4. Do NOT use any outside medical knowledge. Do NOT speculate.
5. Keep the answer to 2-5 sentences, plain text, no markdown.

SOURCES:
{sources}

QUESTION: {question}

ANSWER (with [N] citations):"""

VALIDATION_PROMPT = """You are a strict fact-checker for a healthcare RAG system.

Given the SOURCES and an ANSWER, decide whether every factual claim in the ANSWER is
directly supported by the SOURCES. Ignore citation formatting itself; check facts.

Return ONLY a JSON object with this exact shape (no markdown, no extra text):
{{"grounded": true | false,
  "unsupported_claims": ["claim 1", "claim 2"],
  "reasoning": "one short sentence"}}

SOURCES:
{sources}

ANSWER:
{answer}

JSON:"""


def format_sources(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i+1}] ({c['source']}) {c['text']}" for i, c in enumerate(chunks))


def parse_json_blob(text: str) -> dict[str, Any]:
    """Tolerant JSON parser: strip code fences, find first {...} block."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"grounded": None, "unsupported_claims": [], "reasoning": f"validator returned non-JSON: {text[:200]}"}


def llm(prompt: str, *, json_mode: bool = False) -> str:
    resp = CLIENT.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=VALIDATOR_CONFIG if json_mode else GEN_CONFIG,
    )
    return (resp.text or "").strip()


# ---------- API ----------

class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class SourceOut(BaseModel):
    id: str
    source: str
    score: float
    snippet: str


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceOut]
    validation: dict
    citation_check: dict
    abstained: bool


app = FastAPI(title="Healthcare RAG", version="0.1.0")


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(CHUNKS), "model": MODEL_NAME}


@app.post("/ask", response_model=AskResponse)
def ask(q: Query) -> AskResponse:
    retrieved = retrieve(q.question, k=TOP_K)

    if not retrieved:
        return AskResponse(
            question=q.question,
            answer="I don't have enough evidence in the provided sources to answer this question.",
            sources=[],
            validation={"grounded": True, "unsupported_claims": [], "reasoning": "no relevant sources retrieved"},
            citation_check={"cited": [], "all_valid": True},
            abstained=True,
        )

    sources_str = format_sources(retrieved)
    answer = llm(GENERATION_PROMPT.format(sources=sources_str, question=q.question))

    # Citation check (deterministic)
    cited = sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer)})
    all_valid = all(1 <= c <= len(retrieved) for c in cited)

    abstained = answer.lower().startswith("i don't have enough evidence")

    # LLM-judge validation (skipped on abstain to save a call)
    if abstained:
        validation = {"grounded": True, "unsupported_claims": [], "reasoning": "model abstained"}
    else:
        raw = llm(VALIDATION_PROMPT.format(sources=sources_str, answer=answer), json_mode=True)
        validation = parse_json_blob(raw)

    return AskResponse(
        question=q.question,
        answer=answer,
        sources=[
            SourceOut(
                id=c["id"],
                source=c["source"],
                score=c["score"],
                snippet=c["text"][:240] + ("..." if len(c["text"]) > 240 else ""),
            )
            for c in retrieved
        ],
        validation=validation,
        citation_check={"cited": cited, "all_valid": all_valid},
        abstained=abstained,
    )


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
