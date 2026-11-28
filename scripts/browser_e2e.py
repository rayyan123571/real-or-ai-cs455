"""
Browser end-to-end test of the web app (Playwright + Chrome).

    python scripts/browser_e2e.py http://localhost:8501 /path/to/fixtures expected.json

Fixtures: car.jpg, dog.jpeg, meerkat.png (valid), broken.png (truncated),
notimage.png (text renamed to .png), tiny.png (16 px), anim.gif (wrong type),
huge.png (> 10 MB). expected.json maps file name -> prob_ai from the
inference code run directly, so the page can be checked against the model.
"""

import json
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

URL, FIX = sys.argv[1].rstrip("/"), Path(sys.argv[2])
EXPECTED = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else {}
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


def no_exception(pg):
    return pg.locator('[data-testid="stException"]').count() == 0


def open_detect(pg):
    pg.goto(URL + "/detect", wait_until="networkidle")
    pg.wait_for_selector('input[type="file"]', state="attached", timeout=120_000)
    pg.wait_for_timeout(1500)


def upload(pg, path):
    pg.locator('input[type="file"]').first.set_input_files(str(path))
    pg.wait_for_timeout(3500)


def analyse(pg, timeout=120):
    pg.get_by_role("button", name="Analyze image").click()
    t = time.time()
    while time.time() - t < timeout:
        if pg.locator(".result").count():
            return pg.locator('[role="status"]').first.inner_text()
        pg.wait_for_timeout(500)
    return ""


def shown_ai_prob(pg):
    txt = pg.locator(".bars .bar").first.inner_text()
    m = re.search(r"(>99|<1|\d+)%", txt)
    return m.group(1) if m else None


def fmt(p):
    return ">99" if p >= 0.995 else ("<1" if p < 0.005 else f"{p * 100:.0f}")


with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
    ctx = b.new_context(viewport={"width": 1280, "height": 1000})
    pg = ctx.new_page()
    t0 = time.time()
    pg.goto(URL, wait_until="networkidle")
    pg.wait_for_selector("text=Can You Tell", timeout=180_000)
    check("1 app starts and home renders", no_exception(pg), f"{time.time() - t0:.0f}s")

    open_detect(pg)
    for f, label in [("car.jpg", "JPG"), ("dog.jpeg", "JPEG"), ("meerkat.png", "PNG")]:
        upload(pg, FIX / f)
        ok_loaded = pg.get_by_role("button", name="Analyze image").count() == 1
        status = analyse(pg)
        verdict = next((v for v in ("REAL IMAGE", "AI-GENERATED", "UNCERTAIN") if v in status), None)
        shown = shown_ai_prob(pg) if status else None
        exp = EXPECTED.get(f)
        check(f"valid {label} upload is analysed", ok_loaded and verdict and no_exception(pg), f"{f}: {verdict}")
        if exp is not None:
            exp_label = "AI-GENERATED" if exp >= .65 else ("REAL IMAGE" if exp <= .35 else "UNCERTAIN")
            check(f"{label}: label and probability match the model", verdict == exp_label and shown == fmt(exp),
                  f"page {shown}% {verdict}, model {exp:.4f} {exp_label}")
        pg.get_by_role("button", name="Replace image").click()
        pg.wait_for_timeout(1500)
    check("replace/repeat uploads keep working", no_exception(pg))

    # a new image must never show the previous result
    upload(pg, FIX / "car.jpg")
    check("new image does not show the previous result", pg.locator(".result").count() == 0
          and pg.get_by_text("Ready to analyze").count() == 1)
    pg.get_by_role("button", name="Remove image").click()
    pg.wait_for_timeout(1500)
    check("remove image clears it", pg.get_by_text("Your result appears here").count() == 1)

    for f, why in [("broken.png", "damaged"), ("notimage.png", "supported image"), ("tiny.png", "pixels")]:
        upload(pg, FIX / f)
        err = pg.locator('[data-testid="stAlert"]').all_inner_texts()
        check(f"rejects {f}", any(why in e for e in err) and pg.locator(".result").count() == 0
              and no_exception(pg), " | ".join(err)[:140])
        open_detect(pg)

    pg.locator('input[type="file"]').first.set_input_files(str(FIX / "anim.gif"))
    pg.wait_for_timeout(2500)
    check("rejects unsupported .gif type", pg.get_by_role("button", name="Analyze image").count() == 0
          and no_exception(pg), pg.locator('[data-testid="stFileUploader"]').inner_text()[:120].replace("\n", " "))
    open_detect(pg)
    pg.locator('input[type="file"]').first.set_input_files(str(FIX / "huge.png"))
    pg.wait_for_timeout(3000)
    check("rejects file over 10 MB", pg.get_by_role("button", name="Analyze image").count() == 0
          and no_exception(pg), pg.locator('[data-testid="stFileUploader"]').inner_text()[:120].replace("\n", " "))

    # two independent sessions must not see each other's image or result
    open_detect(pg)
    upload(pg, FIX / "meerkat.png")
    analyse(pg)
    other = b.new_context(viewport={"width": 1280, "height": 1000}).new_page()
    open_detect(other)
    first_has = pg.locator(".result").count() == 1 and pg.get_by_text("meerkat.png").count() >= 1
    check("sessions are isolated", first_has and other.locator(".result").count() == 0
          and other.locator(".file-meta").count() == 0 and other.get_by_text("meerkat.png").count() == 0
          and other.get_by_text("Your result appears here").count() == 1,
          "second browser sees an empty upload page while the first shows its result")

    # evidence tabs run on demand
    for tab in ["Where the model looked", "Frequency view", "Stress test", "Compare detectors"]:
        pg.get_by_role("tab", name=tab).click()
        pg.wait_for_timeout(2000)
        t = time.time()
        while time.time() - t < 150 and pg.locator('[data-testid="stSpinner"]').count():
            pg.wait_for_timeout(1000)
        pg.wait_for_timeout(1500)
        check(f"tab '{tab}' renders", no_exception(pg))

    for path in ["/", "/how-it-works", "/about", "/detect"]:
        for w in (375, 768, 1280):
            pg.set_viewport_size({"width": w, "height": 900})
            pg.goto(URL + path, wait_until="networkidle")
            pg.wait_for_timeout(4000)
            over = pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            check(f"layout {path} @ {w}px: no overflow, no error", over <= 0 and no_exception(pg), f"overflow {over}")
    b.close()

passed = sum(ok for _, ok, _ in results)
print(f"\n{passed}/{len(results)} checks passed")
sys.exit(0 if passed == len(results) else 1)
