"""
Build ready-to-push Hugging Face Space folders (free CPU tier).

    python deploy/prepare_space.py --models models/resnet50.pt models/clip_linear.pt

creates
    deploy/space_web/   Streamlit web app  (Docker Space, port 7860)
    deploy/space_api/   FastAPI REST API   (Docker Space, port 7860)

Then, for each folder (after creating the Space on huggingface.co, SDK = Docker):
    cd deploy/space_web
    git init && git lfs install && git lfs track "*.pt"
    git remote add origin https://huggingface.co/spaces/<user>/real-or-ai
    git add . && git commit -m "deploy" && git push -u origin main
"""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DOCKERFILE = """FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 MODEL_DIR=/app/models HOME=/app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \\
    && pip install --no-cache-dir -r requirements-deploy.txt
COPY . .
RUN useradd -m -u 1000 user && chown -R user /app
USER user
EXPOSE 7860
CMD {cmd}
"""

CMDS = {
    "web": '["streamlit", "run", "app/streamlit_app.py", "--server.port", "7860", "--server.address", "0.0.0.0", '
           '"--server.enableXsrfProtection", "false"]',
    "api": '["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "7860"]',
}

README = """---
title: {title}
emoji: 🔍
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: cc-by-nc-sa-4.0
---

# {title}

CS455 Deep Learning project (Air University Multan). Detects whether an image is a real photo or
AI-generated. Trained on GenImage with a JPEG/size bias fix; explains its decisions with Grad-CAM
and checks C2PA content credentials.

{usage}
"""

USAGE = {
    "web": "Upload an image in the **Check an image** tab.",
    "api": ("Interactive docs at `/docs`.\n\n```bash\ncurl -X POST \"https://<user>-<space>.hf.space/predict?explain=false\" "
            "\\\n  -F \"file=@photo.jpg;type=image/jpeg\"\n```"),
}


def build(kind: str, models: list, out_root: Path):
    out = out_root / f"space_{kind}"
    if out.exists():
        shutil.rmtree(out)
    (out / "models").mkdir(parents=True)
    shutil.copytree(ROOT / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "app", out / "app", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "requirements-deploy.txt", out / "requirements-deploy.txt")
    for m in models:
        shutil.copy(m, out / "models" / Path(m).name)
    (out / "Dockerfile").write_text(DOCKERFILE.format(cmd=CMDS[kind]))
    title = "Real or AI - Web App" if kind == "web" else "Real or AI - API"
    (out / "README.md").write_text(README.format(title=title, usage=USAGE[kind]), encoding="utf-8")
    (out / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"{out}  ({size:.0f} MB)")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True, help="checkpoint files to ship")
    p.add_argument("--out", default=str(ROOT / "deploy"))
    p.add_argument("--only", choices=["web", "api"], default=None)
    a = p.parse_args()
    for kind in ([a.only] if a.only else ["web", "api"]):
        build(kind, a.models, Path(a.out))


if __name__ == "__main__":
    main()
