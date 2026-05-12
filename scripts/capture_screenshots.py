"""Run a set of healthcare questions through the live local app and capture
full-page screenshots as proof of working RAG + validation behavior.

Usage:
    # Make sure `uvicorn app:app --port 8765` is running.
    python scripts/capture_screenshots.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE_URL = "http://127.0.0.1:8765/"
OUT_DIR = Path(__file__).resolve().parent.parent / "screenshots"
OUT_DIR.mkdir(exist_ok=True)

SCENARIOS = [
    ("01_landing",            None),  # just the empty UI
    ("02_diabetes_risk",      "What are the major risk factors for type 2 diabetes?"),
    ("03_cholesterol_ldl_hdl","What is the difference between LDL and HDL cholesterol and what are optimal levels?"),
    ("04_hypertension_stage2","What blood pressure reading defines stage 2 hypertension?"),
    ("05_asthma_quick_relief","What medications are first-line for asthma quick relief?"),
    ("06_covid_severe",       "How is severe COVID-19 treated in hospitalized patients?"),
    ("07_out_of_scope",       "What is the capital of France?"),
]


def run() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1280, "height": 1600},
                                  device_scale_factor=2)
        page = ctx.new_page()

        for name, question in SCENARIOS:
            page.goto(BASE_URL, wait_until="domcontentloaded")

            if question is None:
                page.wait_for_selector("#q")
                out = OUT_DIR / f"{name}.png"
                page.screenshot(path=str(out), full_page=True)
                print(f"✓ {out.name}")
                continue

            page.fill("#q", question)
            page.click("#go")

            # Wait for either a real result badge or an error
            try:
                page.wait_for_function(
                    "() => { const s = document.getElementById('status');"
                    " return s && !s.textContent.includes('thinking'); }",
                    timeout=45_000,
                )
            except Exception as e:
                print(f"✗ {name}: timed out ({e})", file=sys.stderr)
                page.screenshot(path=str(OUT_DIR / f"{name}_TIMEOUT.png"), full_page=True)
                continue

            page.wait_for_timeout(400)  # let render settle
            out = OUT_DIR / f"{name}.png"
            page.screenshot(path=str(out), full_page=True)
            print(f"✓ {out.name}")

        browser.close()


if __name__ == "__main__":
    run()
