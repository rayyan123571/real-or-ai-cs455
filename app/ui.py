"""Design system, shared state and small components of the Real-or-AI web app.

Design tokens come from the UI/UX Pro Max design-system search for an
"AI SaaS tool, dark mode" product: Dark Mode (OLED) base on deep navy,
Space Grotesk + DM Sans ("Tech Startup" pairing), one electric-blue accent
with a purple partner for the few gradients, glass only on the navbar and
the hero visual, 150-300 ms transitions that respect reduced motion.
"""

import base64
import hashlib
import io
import ipaddress
import json
import os
import socket
import sys
from pathlib import Path
from urllib.parse import urljoin, urlparse

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.inference import ImageRejected, Predictor, load_image  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
EXAMPLES = json.loads((APP_DIR / "examples" / "examples.json").read_text())
RESULTS = json.loads((APP_DIR / "assets" / "results.json").read_text())

DEFAULT_MODEL_REPO = "rayyanch/real-or-ai-models"
MAX_MB = 10
REPO_URL = "https://github.com/rayyan123571/real-or-ai-cs455"

# ---------------------------------------------------------------- tokens
BG, SURFACE, SURFACE_2 = "#070B16", "#0E1628", "#131D33"
TEXT, MUTED, FAINT = "#E7ECF5", "#9AA6BD", "#7C879E"
BLUE, BLUE_BTN, PURPLE = "#4C7DFF", "#2F5BEA", "#7C4DFF"
REAL, AI, UNSURE = "#34D399", "#FB7185", "#FBBF24"
LINE = "rgba(148,163,184,.14)"

MODEL_ORDER = ["realorai_modern", "commfor_vits384", "clip_vitl14", "efficientnet_b0"]

MODEL_NOTES = {
    "realorai_modern": ("Real or AI? 2025 detector (recommended)",
                        "Our head trained on 19 image generators from 2025 (Gemini, GPT Image, Flux, Midjourney "
                        "v7, Imagen 4 and more) and real photos, on top of the frozen Community Forensics backbone."),
    "clip_vitl14": ("CLIP ViT-L/14 detector (GenImage)",
                    "Our first model: frozen CLIP ViT-L/14 with a trained linear head, trained on GenImage "
                    "(Stable Diffusion 1.5, BigGAN, ADM). 83.2% on older unseen generators, weak on 2025 ones."),
    "commfor_vits384": ("Community Forensics detector",
                        "ViT-S/16 published by Park & Owens (CVPR 2025), trained on 2.7M images from 4,803 "
                        "generators; used as released under its MIT licence. Rarely flags real photos, but in our tests it caught "
                        "only 44% of images from 2025 generators."),
    "efficientnet_b0": ("EfficientNet-B0 detector",
                        "Small CNN fine-tuned on camera photos and Stable Diffusion 1.5 only. Very sure of "
                        "itself on that generator, weak on others. Kept for comparison."),
}

ICONS = {  # 24px Lucide-style outline icons, inline so nothing loads from a CDN
    "scan": '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M7 12h10"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5"/><path d="M12 3v12"/>',
    "cpu": '<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 9h6v6H9zM9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
    "eye": '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7l10-5z"/><path d="m2 17 10 5 10-5M2 12l10 5 10-5"/>',
    "gauge": '<path d="M12 14 16 10"/><path d="M3.3 19A10 10 0 1 1 20.7 19"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M9 13h6M9 17h4"/>',
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m8 12 3 3 5-6"/>',
    "spark": '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M5.6 5.6l2.8 2.8M15.6 15.6l2.8 2.8M5.6 18.4l2.8-2.8M15.6 8.4l2.8-2.8"/>',
    "help": '<circle cx="12" cy="12" r="10"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3M12 17h.01"/>',
    "github": '<path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.9a3.4 3.4 0 0 0-.9-2.6c3.1-.4 6.4-1.5 6.4-7A5.4 5.4 0 0 0 20 4.8 5 5 0 0 0 19.9 1S18.7.6 16 2.5a13.4 13.4 0 0 0-7 0C6.3.6 5.1 1 5.1 1A5 5 0 0 0 5 4.8a5.4 5.4 0 0 0-1.5 3.7c0 5.4 3.3 6.6 6.4 7A3.4 3.4 0 0 0 9 18.1V22"/>',
}


def icon(name: str, size: int = 20, cls: str = "") -> str:
    return (f'<svg class="ic {cls}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" '
            f'aria-hidden="true">{ICONS[name]}</svg>')


CSS = """
<style>
:root{
  --bg:#070B16; --bg-2:#0A1020; --surface:#0E1628; --surface-2:#131D33; --line:rgba(148,163,184,.14);
  --line-2:rgba(148,163,184,.24); --text:#E7ECF5; --muted:#9AA6BD; --faint:#7C879E;
  --blue:#4C7DFF; --blue-btn:#2F5BEA; --purple:#7C4DFF; --real:#34D399; --ai:#FB7185; --unsure:#FBBF24;
  --grad:linear-gradient(135deg,#2F5BEA 0%,#6D4AFF 100%);
  --r-sm:8px; --r-md:12px; --r-lg:16px; --r-xl:24px;
  --s1:4px; --s2:8px; --s3:12px; --s4:16px; --s5:20px; --s6:24px; --s8:32px; --s10:40px; --s12:48px; --s16:64px; --s20:80px;
  --t-meta:.75rem; --t-sm:.875rem; --t-body:1rem; --t-lg:1.125rem; --t-h4:1.25rem; --t-h3:1.5rem; --t-h2:2rem; --t-h1:2.5rem; --t-hero:3.25rem;
  --ease:cubic-bezier(.2,.7,.2,1); --fast:150ms; --mid:250ms;
  --shadow:0 1px 2px rgba(0,0,0,.3), 0 8px 24px rgba(0,0,0,.25);
}
html, body, .stApp { background:var(--bg); }
.stApp { background:
   radial-gradient(900px 480px at 12% -8%, rgba(47,91,234,.16), transparent 60%),
   radial-gradient(800px 420px at 92% 0%, rgba(124,77,255,.12), transparent 60%), var(--bg); }
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebarCollapsedControl"] { display:none !important; }
[data-testid="stMainBlockContainer"] { max-width:1200px; padding:var(--s4) var(--s6) var(--s12); }
.block-container { padding-top:var(--s4) !important; }
h1,h2,h3,h4 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.02em; color:var(--text); }
h1 { line-height:1.15 !important; } h2,h3 { line-height:1.25 !important; }
p, li { line-height:1.6; }
a { color:#7DA2FF; }
.muted { color:var(--muted); } .faint { color:var(--faint); }
.meta { color:var(--muted); font-size:var(--t-meta); line-height:1.45; }
.sm { font-size:var(--t-sm); line-height:1.55; }
.ic { flex:none; vertical-align:middle; }
.prose { max-width:68ch; }

/* ---------- navbar (glass) ---------- */
.st-key-navbar { position:sticky; top:var(--s3); z-index:100; background:rgba(10,16,32,.72);
  -webkit-backdrop-filter:blur(14px); backdrop-filter:blur(14px); border:1px solid var(--line-2);
  border-radius:var(--r-lg); padding:var(--s2) var(--s4) !important; margin-bottom:var(--s8); }
@supports not ((backdrop-filter:blur(1px)) or (-webkit-backdrop-filter:blur(1px))) { .st-key-navbar { background:#0B1222; } }
.st-key-navbar [data-testid="stHorizontalBlock"] { align-items:center; gap:var(--s2); flex-wrap:nowrap; }
.brand { display:flex; align-items:center; gap:var(--s3); text-decoration:none; color:var(--text); }
.brand .mark { width:36px; height:36px; border-radius:10px; background:var(--grad); display:grid; place-items:center; color:#fff; }
.brand b { font-family:'Space Grotesk',sans-serif; font-size:var(--t-lg); font-weight:600; letter-spacing:-.01em; }
.brand span { display:block; font-size:var(--t-meta); color:var(--muted); font-weight:400; }
[data-testid="stPageLink"] a { min-height:44px; padding:0 var(--s3); border-radius:var(--r-sm); display:flex; align-items:center;
  transition:background var(--fast) var(--ease), color var(--fast) var(--ease); }
[data-testid="stPageLink"] a:hover { background:rgba(148,163,184,.10); }
[data-testid="stPageLink"] a p, [data-testid="stPageLink"] a span { color:var(--muted) !important; font-weight:500; font-size:var(--t-sm); white-space:nowrap; }
[data-testid="stPageLink"] a[aria-current="page"], [data-testid="stPageLink"] a[data-active="true"] { background:rgba(76,125,255,.14); }
[data-testid="stPageLink"] a[aria-current="page"] p, [data-testid="stPageLink"] a[aria-current="page"] span { color:var(--text) !important; }
.st-key-nav_menu { display:none; }
.st-key-navbar [data-testid="stColumn"]:has(.st-key-nav_menu) { display:none; }
@media (max-width: 860px) { .st-key-navbar [data-testid="stColumn"]:has(.st-key-nav_menu) { display:block; }
  .st-key-navbar [data-testid="stColumn"]:has(.st-key-nav_links), .st-key-navbar [data-testid="stColumn"]:has(.st-key-nav_cta) { display:none; }
  .st-key-navbar [data-testid="stColumn"] { width:auto !important; flex:1 1 auto !important; min-width:0 !important; }
  .st-key-navbar [data-testid="stColumn"]:has(.st-key-nav_menu) { flex:0 0 auto !important; } }
@media (max-width: 860px) { .st-key-nav_links { display:none; } .st-key-nav_menu { display:block; } .st-key-nav_cta { display:none; } }

/* ---------- buttons ---------- */
[data-testid^="stBaseButton"] { min-height:44px; border-radius:var(--r-sm); font-weight:500;
  transition:transform var(--fast) var(--ease), background var(--fast) var(--ease), border-color var(--fast) var(--ease), box-shadow var(--fast) var(--ease); }
[data-testid^="stBaseButton"] p { font-weight:500; font-size:var(--t-sm); }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] { background:var(--grad) !important; border:0 !important; color:#fff !important;
  box-shadow:0 6px 20px rgba(47,91,234,.28); }
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover { transform:translateY(-1px); box-shadow:0 8px 26px rgba(47,91,234,.38); }
[data-testid="stBaseButton-primary"]:active { transform:translateY(0); }
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"], [data-testid="stDownloadButton"] button {
  background:var(--surface-2) !important; border:1px solid var(--line-2) !important; color:var(--text) !important; }
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stBaseButton-secondaryFormSubmit"]:hover, [data-testid="stDownloadButton"] button:hover {
  border-color:rgba(76,125,255,.6) !important; background:#18233D !important; }
[data-testid^="stBaseButton"]:disabled { opacity:.45; transform:none; box-shadow:none; }
button:focus-visible, a:focus-visible, [role="tab"]:focus-visible, input:focus-visible, summary:focus-visible {
  outline:2px solid var(--blue) !important; outline-offset:2px; }
button, a, summary, [role="tab"] { cursor:pointer; }

/* ---------- cards ---------- */
[class*="st-key-card"] { background:linear-gradient(180deg, rgba(19,29,51,.9), rgba(14,22,40,.9)); border:1px solid var(--line);
  border-radius:var(--r-lg); padding:var(--s6) !important; box-shadow:var(--shadow); }
[class*="st-key-card"] [class*="st-key-card"] { box-shadow:none; background:var(--surface-2); padding:var(--s4) !important; }

/* ---------- inputs ---------- */
[data-testid="stFileUploaderDropzone"] { background:rgba(76,125,255,.05); border:1.5px dashed rgba(124,150,255,.45);
  border-radius:var(--r-md); min-height:168px; padding:var(--s6); transition:border-color var(--fast), background var(--fast); }
[data-testid="stFileUploaderDropzone"]:hover { border-color:var(--blue); background:rgba(76,125,255,.09); }
[data-testid="stFileUploaderDropzoneInstructions"] span { color:var(--text); }
[data-testid="stFileUploaderDropzoneInstructions"] small { color:var(--muted); }
[data-testid="stWidgetLabel"] p { font-weight:500; font-size:var(--t-sm); color:var(--text); }
[data-testid="stCaptionContainer"] { color:var(--muted); font-size:var(--t-sm); }
[data-testid="stTab"] { min-height:44px; } [data-testid="stTab"] p { font-weight:500; font-size:var(--t-sm); }
[data-testid="stExpander"] details { background:var(--surface); border:1px solid var(--line); border-radius:var(--r-md); }
[data-testid="stExpander"] summary { min-height:52px; } [data-testid="stExpander"] summary p { font-weight:500; font-size:var(--t-body); }
[data-testid="stAlert"] { border-radius:var(--r-md); }

/* ---------- page head ---------- */
.eyebrow { display:inline-flex; align-items:center; gap:var(--s2); color:#B9C8FF; font-size:var(--t-sm); font-weight:500;
  padding:var(--s1) var(--s3); border:1px solid rgba(124,150,255,.3); border-radius:999px; background:rgba(76,125,255,.08); }
.page-head { margin:0 0 var(--s8); } .page-head h1 { font-size:var(--t-h1) !important; margin:var(--s3) 0 var(--s2); padding:0; }
.page-head p { color:var(--muted); font-size:var(--t-lg); max-width:62ch; margin:0; }
.section-head { margin:var(--s16) 0 var(--s6); } .section-head h2 { font-size:var(--t-h2) !important; margin:var(--s3) 0 var(--s2); padding:0; }
.section-head p { color:var(--muted); max-width:62ch; margin:0; }

/* ---------- hero ---------- */
.hero { display:grid; grid-template-columns:1.1fr .9fr; gap:var(--s12); align-items:center; padding:var(--s8) 0 var(--s4); }
.hero h1 { font-size:var(--t-hero) !important; line-height:1.08 !important; margin:var(--s5) 0 var(--s5); padding:0; letter-spacing:-.03em; }
.hero h1 em { font-style:normal; background:linear-gradient(90deg,#8FB0FF,#B49CFF); -webkit-background-clip:text; background-clip:text; color:transparent; }
.hero p.lead { color:var(--muted); font-size:var(--t-lg); max-width:52ch; margin:0 0 var(--s8); }
.tech { display:flex; flex-wrap:wrap; gap:var(--s2) var(--s5); margin-top:var(--s8); color:var(--muted); font-size:var(--t-sm); }
.tech span { display:inline-flex; align-items:center; gap:var(--s2); }
.tech .ic { color:#8FB0FF; }
.hero-visual { position:relative; border-radius:var(--r-xl); padding:var(--s4); background:rgba(19,29,51,.55);
  -webkit-backdrop-filter:blur(12px); backdrop-filter:blur(12px); border:1px solid var(--line-2); box-shadow:0 30px 80px rgba(8,12,30,.6); }
.hero-grid { display:grid; grid-template-columns:1fr 1fr; gap:var(--s3); }
.hero-tile { position:relative; border-radius:var(--r-md); overflow:hidden; aspect-ratio:1/1; background:#0B1222; }
.hero-tile img { width:100%; height:100%; object-fit:cover; display:block; }
.hero-tile .tag { position:absolute; left:var(--s2); bottom:var(--s2); font-size:var(--t-meta); padding:2px var(--s2);
  border-radius:6px; background:rgba(7,11,22,.78); color:var(--text); border:1px solid var(--line-2); }
.hero-tile .tag i { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }
.scanline { position:absolute; left:0; right:0; height:2px; top:0; background:linear-gradient(90deg,transparent,#8FB0FF,transparent);
  box-shadow:0 0 12px rgba(143,176,255,.7); animation:scan 3.2s var(--ease) infinite; opacity:.9; }
@keyframes scan { 0%{ transform:translateY(0);} 50%{ transform:translateY(calc(var(--h,340px) - 2px)); } 100%{ transform:translateY(0);} }
.hero-caption { display:flex; justify-content:space-between; align-items:center; margin-top:var(--s3); color:var(--muted); font-size:var(--t-meta); }
.fade-in { animation:fade .45s var(--ease) both; } @keyframes fade { from{opacity:0; transform:translateY(8px);} to{opacity:1; transform:none;} }

/* ---------- feature / step cards (HTML) ---------- */
.grid { display:grid; gap:var(--s4); } .g4 { grid-template-columns:repeat(4,1fr); } .g3 { grid-template-columns:repeat(3,1fr); } .g2 { grid-template-columns:repeat(2,1fr); }
.tile { background:linear-gradient(180deg, rgba(19,29,51,.85), rgba(14,22,40,.85)); border:1px solid var(--line); border-radius:var(--r-lg);
  padding:var(--s6); transition:border-color var(--mid) var(--ease), transform var(--mid) var(--ease); }
.tile:hover { border-color:rgba(124,150,255,.35); transform:translateY(-2px); }
.tile .ib { width:40px; height:40px; border-radius:10px; display:grid; place-items:center; color:#B9C8FF; background:rgba(76,125,255,.12);
  border:1px solid rgba(124,150,255,.22); margin-bottom:var(--s4); }
.tile h3 { font-size:var(--t-lg) !important; margin:0 0 var(--s2); padding:0; font-weight:600; }
.tile p { color:var(--muted); font-size:var(--t-sm); margin:0; }
.tile .n { font-family:'Space Grotesk',sans-serif; color:#8FB0FF; font-size:var(--t-sm); font-weight:500; margin-bottom:var(--s3); display:block; }
.grid + * , .grid { margin-bottom:var(--s2); }
[class*="st-key-card"] h3 { font-size:var(--t-h4) !important; }
.kpi b { display:block; font-family:'Space Grotesk',sans-serif; font-size:var(--t-h2); font-weight:600; line-height:1.15; letter-spacing:-.02em; font-variant-numeric:tabular-nums; }
.kpi span { color:var(--muted); font-size:var(--t-sm); display:block; margin-top:var(--s1); }
.cta-band, .st-key-cta_band { margin:var(--s16) 0 var(--s8); padding:var(--s10); border-radius:var(--r-xl); border:1px solid rgba(124,150,255,.25);
  background:radial-gradient(600px 200px at 0% 0%, rgba(47,91,234,.25), transparent 70%), radial-gradient(600px 200px at 100% 100%, rgba(124,77,255,.2), transparent 70%), var(--surface); padding:var(--s10) !important; }
.cta-band h2, .st-key-cta_band h2 { font-size:var(--t-h2) !important; margin:0 0 var(--s2); padding:0; } .cta-band p, .st-key-cta_band [data-testid="stMarkdownContainer"] > p { color:var(--muted); margin:0 0 var(--s6); max-width:56ch; }
.list-check { list-style:none; padding:0; margin:0; } .list-check li { display:flex; gap:var(--s3); padding:var(--s2) 0; color:var(--muted); }
.list-check li .ic { color:var(--unsure); margin-top:3px; }

/* ---------- detection: result ---------- */
.result { display:grid; grid-template-columns:auto 1fr; gap:var(--s6); align-items:center; }
.ring { position:relative; width:148px; height:148px; }
.ring svg { transform:rotate(-90deg); }
.ring .val { position:absolute; inset:0; display:grid; place-items:center; text-align:center; }
.ring .val b { font-family:'Space Grotesk',sans-serif; font-size:2rem; font-weight:600; line-height:1; font-variant-numeric:tabular-nums; }
.ring .val span { display:block; font-size:var(--t-meta); color:var(--muted); margin-top:var(--s1); }
.ring circle.prog { transition:stroke-dashoffset .9s var(--ease); }
.badge { display:inline-flex; align-items:center; gap:var(--s2); font-family:'Space Grotesk',sans-serif; font-weight:600; letter-spacing:.04em;
  font-size:var(--t-sm); padding:var(--s1) var(--s3); border-radius:999px; border:1px solid currentColor; }
.verdict-title { font-family:'Space Grotesk',sans-serif; font-size:var(--t-h3); font-weight:600; margin:var(--s3) 0 var(--s2); line-height:1.25; }
.verdict-note { color:var(--muted); font-size:var(--t-sm); margin:0; max-width:56ch; }
.v-real { color:var(--real); } .v-ai { color:var(--ai); } .v-unsure { color:var(--unsure); }
.bars { margin-top:var(--s6); display:grid; gap:var(--s3); }
.bar .row { display:flex; justify-content:space-between; font-size:var(--t-sm); margin-bottom:6px; }
.bar .row b { font-variant-numeric:tabular-nums; font-weight:600; }
.bar .track { height:8px; border-radius:999px; background:rgba(148,163,184,.14); overflow:hidden; }
.bar .fill { height:100%; border-radius:999px; transition:width .9s var(--ease); }
.warn { display:flex; gap:var(--s3); align-items:flex-start; margin-top:var(--s5); padding:var(--s3) var(--s4); border-radius:var(--r-md);
  background:rgba(251,191,36,.08); border:1px solid rgba(251,191,36,.3); color:#FDE3A7; font-size:var(--t-sm); }
.warn .ic { color:var(--unsure); margin-top:2px; }
.disclaimer { display:flex; gap:var(--s3); margin-top:var(--s5); padding-top:var(--s4); border-top:1px solid var(--line); color:var(--faint); font-size:var(--t-meta); line-height:1.5; }
.facts { display:grid; grid-template-columns:minmax(150px,max-content) 1fr; margin:0; font-size:var(--t-sm); }
.facts dt, .facts dd { padding:var(--s3) 0; border-bottom:1px solid var(--line); margin:0; }
.facts dt { color:var(--muted); padding-right:var(--s6); } .facts dd { font-variant-numeric:tabular-nums; }
.facts dt:last-of-type, .facts dd:last-of-type { border-bottom:0; }

/* empty + loading */
.empty { text-align:left; } .empty .ib { width:48px; height:48px; border-radius:12px; display:grid; place-items:center; color:#B9C8FF;
  background:rgba(76,125,255,.12); border:1px solid rgba(124,150,255,.22); margin-bottom:var(--s4); }
.empty h3 { font-size:var(--t-h4) !important; margin:0 0 var(--s2); padding:0; } .empty p { color:var(--muted); margin:0 0 var(--s4); max-width:52ch; }
.scanning { position:relative; border-radius:var(--r-md); overflow:hidden; background:#0B1222; }
.scanning img { width:100%; display:block; opacity:.55; filter:saturate(.7); }
.scanning .scanline { animation-duration:1.6s; }
.scanning .label { position:absolute; inset:auto 0 0 0; padding:var(--s3) var(--s4); background:linear-gradient(0deg, rgba(7,11,22,.92), transparent);
  display:flex; align-items:center; gap:var(--s2); font-weight:500; }
.dots::after { content:''; display:inline-block; width:1.2em; text-align:left; animation:dots 1.2s steps(4,end) infinite; }
@keyframes dots { 0%{content:'';} 25%{content:'.';} 50%{content:'..';} 75%{content:'...';} }
.sk { background:rgba(148,163,184,.12); border-radius:8px; animation:pulse 1.2s ease-in-out infinite alternate; }
@keyframes pulse { from{opacity:1;} to{opacity:.45;} }
.file-meta { display:flex; flex-wrap:wrap; gap:var(--s1) var(--s4); color:var(--muted); font-size:var(--t-meta); margin-top:var(--s3); }
.ex-name { font-weight:600; font-size:var(--t-sm); margin:var(--s3) 0 0; }
.ex-truth { font-size:var(--t-meta); color:var(--muted); margin:2px 0 var(--s3); }
.ex-truth i { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }

/* ---------- footer ---------- */
.footer { margin-top:var(--s10); padding:var(--s8) 0 var(--s4); border-top:1px solid var(--line); display:grid;
  grid-template-columns:1.4fr 1fr 1fr; gap:var(--s8); color:var(--muted); font-size:var(--t-sm); }
.footer h4 { font-size:var(--t-sm) !important; color:var(--text); margin:0 0 var(--s3); padding:0; font-weight:600; }
.footer ul { list-style:none; padding:0 !important; margin:0 !important; } html body .stApp .footer ul li { padding:var(--s1) 0; margin:0 !important; margin-inline-start:0 !important; padding-inline-start:0 !important; list-style:none; }
.footer a { color:var(--muted); text-decoration:none; } .footer a:hover { color:var(--text); }
.footer .fine { grid-column:1/-1; color:var(--faint); font-size:var(--t-meta); padding-top:var(--s4); border-top:1px solid var(--line); }

/* Streamlit's markdown sets its own p size; component classes must win */
[data-testid="stMarkdownContainer"] .verdict-title { font-size:var(--t-h3) !important; margin:var(--s3) 0 var(--s2) !important; }
[data-testid="stMarkdownContainer"] .verdict-note, [data-testid="stMarkdownContainer"] .sm, [data-testid="stMarkdownContainer"] .ex-name,
[data-testid="stMarkdownContainer"] .tile p, [data-testid="stMarkdownContainer"] .empty p { font-size:var(--t-sm) !important; }
[data-testid="stMarkdownContainer"] .meta, [data-testid="stMarkdownContainer"] .ex-truth, [data-testid="stMarkdownContainer"] .file-meta,
[data-testid="stMarkdownContainer"] .disclaimer, [data-testid="stMarkdownContainer"] .hero-caption { font-size:var(--t-meta) !important; }
[data-testid="stMarkdownContainer"] .empty p { font-size:var(--t-body) !important; }
.scanning img { width:100% !important; max-width:none !important; }
[data-testid="stFileUploaderDropzone"] { flex-direction:column; justify-content:center; align-items:center; gap:var(--s3); text-align:center; }
[data-testid="stFileUploaderDropzone"]::before { content:"Drag and drop an image here"; font-weight:500; color:var(--text); font-size:var(--t-body); }
[data-testid="stFileUploaderDropzoneInstructions"] { align-items:center; }

/* ---------- responsive ---------- */
@media (max-width: 1024px) { .g4 { grid-template-columns:repeat(2,1fr); } .hero { gap:var(--s8); } }
@media (max-width: 860px) {
  .hero { grid-template-columns:1fr; } .hero h1 { font-size:2.5rem !important; }
  .g3, .g2 { grid-template-columns:1fr; } .footer { grid-template-columns:1fr; gap:var(--s6); }
}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding:var(--s3) var(--s4) var(--s10); }
  .g4 { grid-template-columns:1fr; } .g4.kpis { grid-template-columns:1fr 1fr; } .hero h1 { font-size:2.125rem !important; } .page-head h1 { font-size:2rem !important; }
  .result { grid-template-columns:1fr; justify-items:start; } .facts { grid-template-columns:1fr; } .facts dt { border-bottom:0; padding-bottom:0; }
  .cta-band, .st-key-cta_band { padding:var(--s6) !important; } [class*="st-key-card"] { padding:var(--s4) !important; } .section-head { margin-top:var(--s12); }
}
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation:none !important; transition:none !important; } .scanline { display:none; } }
</style>
"""


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ model access
def _setting(key, default=None):
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.environ.get(key, default)


def _limit_memory_growth():
    """Free hosting has a hard memory cap. glibc gives every thread its own
    malloc arena and keeps freed memory, so a multi-user Streamlit server can
    grow far past what the models need. Cap the arenas and CPU threads."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").mallopt(-8, 2)  # M_ARENA_MAX = 2
    except Exception:
        pass
    try:
        import torch

        torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    except Exception:
        pass


@st.cache_resource(show_spinner="Starting up: loading the trained detector (about a minute the first time)")
def get_predictor() -> Predictor:
    _limit_memory_growth()
    return Predictor(_setting("MODEL_DIR", str(config.MODEL_DIR)),
                     model_repo=_setting("MODEL_REPO", DEFAULT_MODEL_REPO))


def ordered_models(names) -> list:
    return sorted(names, key=lambda n: MODEL_ORDER.index(n) if n in MODEL_ORDER else 99)


def model_title(name: str) -> str:
    return MODEL_NOTES.get(name, (name, ""))[0]


def _trim():
    from src.inference import _release_memory
    _release_memory()


# Results are cached by the image's hash, so only someone who uploads the very
# same bytes gets the same entry back; entries expire after an hour.
@st.cache_data(max_entries=64, ttl=3600, show_spinner=False)
def analyse(image_hash: str, data: bytes, model_name: str) -> dict:
    out = get_predictor().predict(data, model_name, explain=False, provenance=True)
    _trim()
    return out


@st.cache_data(max_entries=8, ttl=1800, show_spinner=False)
def heat(image_hash: str, data: bytes, model_name: str):
    h, rgb = get_predictor().heatmap(load_image(data), model_name)
    _trim()
    return h.astype(np.float32), rgb.astype(np.float32)


def prob(img: Image.Image, model_name: str) -> float:
    return get_predictor().prob_ai(img, model_name)


# ------------------------------------------------------------------ uploads and session state
def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:20]


def validate(data: bytes) -> Image.Image:
    """Raise ImageRejected (user-facing message) unless `data` is a safe, readable image."""
    if not data:
        raise ImageRejected("That file is empty. Choose an image file.")
    if len(data) > MAX_MB * 1024 * 1024:
        raise ImageRejected(f"That file is {len(data) / 2**20:.1f} MB; the limit is {MAX_MB} MB. "
                            "Use a smaller copy of the image.")
    return load_image(data)


def set_image(data: bytes, name: str, source: str) -> bool:
    """Validate and store the image for this browser session only. Clears the
    previous result so it can never show next to a different picture."""
    try:
        pil = validate(data)
    except ImageRejected as e:
        st.session_state["upload_error"] = str(e)
        return False
    st.session_state.pop("upload_error", None)
    st.session_state["image"] = {"data": data, "name": name[:80], "source": source, "hash": digest(data),
                                 "size": pil.size, "format": pil.format or "image"}
    st.session_state["analysed"] = None
    return True


def clear_image():
    for k in ("image", "analysed", "upload_error"):
        st.session_state.pop(k, None)
    st.session_state["uploader_n"] = st.session_state.get("uploader_n", 0) + 1


def current_image():
    return st.session_state.get("image")


def remember(res: dict, img: dict):
    hist = st.session_state.setdefault("history", [])
    key = (img["hash"], res["model"])
    if hist and hist[0]["key"] == key:
        return
    hist.insert(0, {"key": key, "name": img["name"], "label": res["label"], "prob": res["prob_ai"]})
    del hist[6:]


def _public_host(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    return True


def fetch_url(url: str) -> bytes:
    """Download an image from a public http(s) link. Refuses private/internal
    addresses (also after redirects), non-image responses and files over MAX_MB."""
    import requests

    url = url.strip()
    for _ in range(4):  # follow at most 3 redirects, checking each hop
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not p.hostname:
            raise ImageRejected("Links have to start with http:// or https://.")
        if not _public_host(p.hostname):
            raise ImageRejected("That link points to a private or unknown address. Use a public image link.")
        r = requests.get(url, timeout=12, stream=True, allow_redirects=False,
                         headers={"User-Agent": "RealOrAI-CS455/1.0"})
        if r.is_redirect:
            url = urljoin(url, r.headers.get("location", ""))
            continue
        break
    else:
        raise ImageRejected("That link redirects too many times. Use the direct image address.")
    if r.status_code >= 400:
        raise ImageRejected(f"The site answered with error {r.status_code}. Check that the link opens in a browser.")
    ctype = r.headers.get("content-type", "")
    if not ctype.startswith("image/"):
        raise ImageRejected("That link opens a web page, not an image. Right-click the picture and choose "
                            "Copy image address.")
    data = b""
    for chunk in r.iter_content(64 * 1024):
        data += chunk
        if len(data) > MAX_MB * 1024 * 1024:
            raise ImageRejected(f"The image behind that link is larger than {MAX_MB} MB.")
    return data


# ------------------------------------------------------------------ components
VERDICT = {
    "AI-generated": ("AI-GENERATED", "v-ai", AI, "Likely AI-generated",
                     "The pixel patterns match images made by image generators. The tabs below show which "
                     "regions carried the most weight."),
    "Real": ("REAL IMAGE", "v-real", REAL, "Likely a real photograph",
             "No strong generator fingerprints were found. Brand-new generators and heavy editing can "
             "still slip past, so treat this as a likelihood."),
    "Uncertain": ("UNCERTAIN", "v-unsure", UNSURE, "The model can't tell with confidence",
                  "The signals point both ways. Heavy compression, resizing and the newest generators make "
                  "this harder. Check where the image came from."),
}


CAL_NOTE = {
    "commfor_vits384": "The percentage is the model's own output as published by its authors. It is a "
                       "likelihood, not a certainty.",
    "realorai_modern": "The percentage comes from a logistic-regression head, so it is a probability estimate; "
                       "tested on held-out 2025 images (see How It Works). It is a likelihood, not a certainty.",
}


def pct_text(p: float) -> str:
    """Percent for people: never claims 0% or 100% certainty."""
    return ">99%" if p >= 0.995 else ("<1%" if p < 0.005 else f"{p * 100:.0f}%")


def ring_svg(value: float, colour: str, size: int = 148) -> str:
    r, w = (size - 14) / 2, 10
    c = 2 * 3.14159 * r
    off = c * (1 - max(0.0, min(1.0, value)))
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" aria-hidden="true">'
            f'<circle cx="{size/2}" cy="{size/2}" r="{r}" fill="none" stroke="rgba(148,163,184,.16)" stroke-width="{w}"/>'
            f'<circle class="prog" cx="{size/2}" cy="{size/2}" r="{r}" fill="none" stroke="{colour}" stroke-width="{w}" '
            f'stroke-linecap="round" stroke-dasharray="{c:.1f}" stroke-dashoffset="{off:.1f}"/></svg>')


def result_html(res: dict) -> str:
    label = res["label"]
    tag, cls, colour, title, note = VERDICT[label]
    p_ai, p_real = res["prob_ai"], res["prob_real"]
    conf = p_ai if label == "AI-generated" else (p_real if label == "Real" else max(p_ai, p_real))
    ring_cap = "confidence" if label != "Uncertain" else "leaning " + ("AI" if p_ai >= p_real else "real")
    warn = ""
    if label == "Uncertain" or conf < 0.8:
        warn = (f'<div class="warn">{icon("alert", 18)}<span><b>Low confidence.</b> The AI probability is '
                f'{pct_text(p_ai)}, close to the middle of the scale. Don\'t rely on this result on its own.'
                f'</span></div>')
    bars = "".join(
        f'<div class="bar"><div class="row"><span>{n}</span><b>{pct_text(v)}</b></div>'
        f'<div class="track"><div class="fill" style="width:{v * 100:.1f}%;background:{c}"></div></div></div>'
        for n, v, c in [("AI-generated", p_ai, AI), ("Real photograph", p_real, REAL)])
    return f"""
<div class="fade-in" role="status" aria-live="polite">
  <div class="result">
    <div class="ring" role="img" aria-label="{title}: {pct_text(conf)} {ring_cap}">
      {ring_svg(conf, colour)}<div class="val"><div><b class="{cls}">{pct_text(conf)}</b><span>{ring_cap}</span></div></div>
    </div>
    <div>
      <span class="badge {cls}">{icon('check' if label == 'Real' else ('alert' if label == 'Uncertain' else 'spark'), 16)}{tag}</span>
      <p class="verdict-title">{title}</p>
      <p class="verdict-note">{note}</p>
    </div>
  </div>
  <div class="bars">{bars}</div>
  {warn}
  <div class="disclaimer">{icon('shield', 16)}<span>This is a model assessment, not proof of authenticity.
  {CAL_NOTE.get(res.get('model'), 'Probabilities are calibrated (Platt scaling) on held-out images from the training generators; on other generators they can be over- or under-confident.' if res.get('calibrated') else 'This model\'s scores are not calibrated, so read them as relative scores, not exact probabilities.')}</span></div>
</div>"""


def scanning_html(img_b64: str) -> str:
    return (f'<div class="scanning" aria-busy="true" style="--h:360px"><img src="data:image/jpeg;base64,{img_b64}" alt="">'
            f'<div class="scanline"></div><div class="label">{icon("scan", 18)}<span class="dots">Analyzing image</span></div></div>')


def empty_html(title: str, text: str, ic: str = "upload") -> str:
    return f'<div class="empty"><div class="ib">{icon(ic, 22)}</div><h3>{title}</h3><p>{text}</p></div>'


def head_html(eyebrow: str, title: str, text: str, ic: str = "spark") -> str:
    return (f'<div class="page-head fade-in"><span class="eyebrow">{icon(ic, 16)}{eyebrow}</span>'
            f'<h1>{title}</h1><p>{text}</p></div>')


def section_html(eyebrow: str, title: str, text: str = "") -> str:
    return (f'<div class="section-head"><span class="eyebrow">{eyebrow}</span><h2>{title}</h2>'
            + (f'<p>{text}</p>' if text else "") + "</div>")


def tiles_html(items, cols=3, numbered=False) -> str:
    out = []
    for i, (ic, title, text) in enumerate(items, 1):
        lead = f'<span class="n">Step {i}</span>' if numbered else f'<div class="ib">{icon(ic, 20)}</div>'
        out.append(f'<div class="tile">{lead}<h3>{title}</h3><p>{text}</p></div>')
    return f'<div class="grid g{cols}">' + "".join(out) + "</div>"


def kpis_html(items) -> str:
    return '<div class="grid g4 kpis">' + "".join(
        f'<div class="tile kpi"><b>{v}</b><span>{t}</span></div>' for v, t in items) + "</div>"


def facts_html(rows: dict) -> str:
    return '<dl class="facts">' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows.items()) + "</dl>"


def thumb(path: Path, size=320) -> Image.Image:
    im = Image.open(path).convert("RGB")
    return ImageOps.fit(im, (size, size), Image.BICUBIC)


def preview_b64(data: bytes, max_side=720) -> str:
    im = load_image(data)
    im.thumbnail((max_side, max_side))
    return image_b64(im, "JPEG")


def truth_colour(truth: str) -> str:
    return REAL if truth == "real" else AI


def blend_heat(rgb: np.ndarray, h: np.ndarray, strength: float) -> Image.Image:
    """Overlay the Grad-CAM map in the app's 'AI' colour."""
    col = np.array([0xFB, 0x71, 0x85], dtype=np.float32) / 255.0
    a = (np.clip(h, 0, 1) ** 1.3)[..., None] * strength
    out = rgb * (1 - a) + col * a
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def spectrum(img: Image.Image, size=256) -> Image.Image:
    """Log-magnitude Fourier spectrum of the centre crop (brightness = energy)."""
    g = ImageOps.fit(img.convert("L"), (size, size), Image.BICUBIC)
    a = np.asarray(g, dtype=np.float32) / 255.0
    a = a - a.mean()
    f = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(a * np.outer(np.hanning(size), np.hanning(size))))))
    lo, hi = np.percentile(f, [1, 99.7])
    f = np.clip((f - lo) / (hi - lo + 1e-9), 0, 1)
    dark = np.array([0x07, 0x0B, 0x16], np.float32) / 255
    light = np.array([0xB9, 0xC8, 0xFF], np.float32) / 255
    rgb = dark + (light - dark) * f[..., None]
    return Image.fromarray((rgb * 255).astype(np.uint8))


def chart(c):
    """Altair chart on the card background instead of Vega's own dark fill."""
    return (c.configure(background="transparent", font="DM Sans")
             .configure_view(strokeOpacity=0)
             .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="rgba(148,163,184,.12)",
                             domainColor="rgba(148,163,184,.25)", tickColor="rgba(148,163,184,.25)",
                             labelFontSize=12, titleFontSize=12, titleFontWeight=500)
             .configure_legend(labelColor=TEXT, labelFontSize=13)
             .configure_header(labelColor=TEXT, labelFontSize=12, titleColor=TEXT))


def image_b64(img: Image.Image, fmt="PNG") -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=88) if fmt == "JPEG" else img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()
