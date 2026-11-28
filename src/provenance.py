"""
Provenance check: does the file itself *say* it is AI-made?

Two signals, both checked before the pixel model runs:
  1. C2PA Content Credentials (OpenAI, Adobe Firefly, Google and others
     attach a signed manifest). Read with the official `c2pa-python` SDK.
  2. Plain metadata left by common tools: Stable Diffusion WebUI / ComfyUI
     write the prompt into PNG text chunks; some apps put the generator name
     in EXIF "Software" or XMP.

Both can be removed by screenshots, re-saving or social-media uploads, so a
missing signal proves nothing - that is why the pixel-based detector exists.
"""

import io
import json
import re

from PIL import Image

AI_HINTS = ["dall-e", "dall·e", "openai", "midjourney", "stable diffusion", "stablediffusion",
            "comfyui", "automatic1111", "novelai", "firefly", "imagen", "gemini", "flux",
            "trainedalgorithmicmedia", "compositewithtrainedalgorithmicmedia", "ideogram", "leonardo"]

# C2PA / IPTC digital source types that mean "made by AI"
AI_SOURCE_TYPES = ["trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia",
                   "algorithmicMedia"]


def _find_hints(text: str) -> list:
    low = text.lower()
    return sorted({h for h in AI_HINTS if h in low})


def check_c2pa(data: bytes) -> dict:
    """Returns {"present": bool, "ai_generated": bool|None, "issuer": str, "detail": str}"""
    try:
        import c2pa
    except ImportError:
        return {"present": False, "ai_generated": None, "detail": "c2pa-python not installed"}
    try:
        reader = c2pa.Reader(io.BytesIO(data))
        manifest_json = reader.json()
    except Exception as e:
        return {"present": False, "ai_generated": None, "detail": f"no C2PA manifest ({type(e).__name__})"}
    try:
        store = json.loads(manifest_json)
    except Exception:
        store = {}
    active = store.get("manifests", {}).get(store.get("active_manifest", ""), {})
    text = json.dumps(active)
    ai = any(t in text for t in AI_SOURCE_TYPES) or bool(_find_hints(text))
    issuer = (active.get("signature_info") or {}).get("issuer") or active.get("claim_generator", "")
    return {"present": True, "ai_generated": ai, "issuer": issuer,
            "detail": "C2PA manifest says AI-generated" if ai else "C2PA manifest present, no AI claim"}


def check_metadata(data: bytes) -> dict:
    """Scan EXIF / PNG text chunks / XMP for generator fingerprints."""
    found, fields = [], {}
    try:
        img = Image.open(io.BytesIO(data))
        info = dict(getattr(img, "info", {}) or {})
        for k, v in info.items():
            if isinstance(v, (str, bytes)):
                s = v.decode("utf-8", "ignore") if isinstance(v, bytes) else v
                if k.lower() in ("parameters", "prompt", "workflow", "software", "comment", "xml:com.adobe.xmp",
                                 "description", "title", "dream", "sd-metadata"):
                    fields[k] = s[:300]
                found += _find_hints(s)
                if k.lower() in ("parameters", "prompt", "workflow", "sd-metadata", "dream"):
                    found.append(f"generation settings in '{k}'")
        exif = img.getexif()
        for tag in (0x0131, 0x010E, 0x013B):  # Software, ImageDescription, Artist
            if tag in exif and isinstance(exif[tag], str):
                fields[f"exif_{tag:#06x}"] = exif[tag][:200]
                found += _find_hints(exif[tag])
    except Exception as e:
        return {"ai_hints": [], "fields": {}, "detail": f"could not read metadata ({type(e).__name__})"}
    xmp = re.search(rb"<x:xmpmeta.*?</x:xmpmeta>", data, re.S)
    if xmp:
        found += _find_hints(xmp.group(0).decode("utf-8", "ignore"))
    found = sorted(set(found))
    return {"ai_hints": found, "fields": fields,
            "detail": ("metadata mentions: " + ", ".join(found)) if found else "no AI hints in metadata"}


def provenance_check(data: bytes) -> dict:
    c = check_c2pa(data)
    m = check_metadata(data)
    if c.get("ai_generated"):
        verdict = "AI (C2PA content credentials)"
    elif m["ai_hints"]:
        verdict = "Likely AI (metadata)"
    elif c.get("present"):
        verdict = "Has content credentials, no AI claim"
    else:
        verdict = "No provenance data - relying on the pixel model"
    return {"verdict": verdict, "c2pa": c, "metadata": m}
