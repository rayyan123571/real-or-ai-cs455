"""End-to-end checks of the whole project on a toy dataset (CPU, ~1-2 min).

    pytest -q
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src import config
from src.data_prep import bias_report, estimate_jpeg_quality, make_splits, manifest_from_folders
from src.transforms import BiasFix, build_eval_transform, build_train_transform, perturb


# ------------------------------------------------------------------ data
def test_jpeg_quality_estimate():
    for q in (30, 75, 96):
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (100, 20, 200)).save(buf, "JPEG", quality=q)
        buf.seek(0)
        assert estimate_jpeg_quality(Image.open(buf)) == q
    assert np.isnan(estimate_jpeg_quality(Image.new("RGB", (8, 8))))


def test_splits_keep_unseen_generators_out_of_training(toy_manifest):
    df = make_splits(pd.read_csv(toy_manifest), ["SD14"])
    train = df[df.split == "train"]
    assert set(train[train.label == 1].generator) == {"SD14"}
    assert "SD14" not in set(df[(df.split == "test_cross") & (df.label == 1)].generator)
    # balanced classes in training
    assert (train.label == 0).sum() == (train.label == 1).sum()
    # no image in two splits
    assert df.filepath.is_unique


def test_bias_fix_and_shortcut_test(toy_manifest):
    df = pd.read_csv(toy_manifest)
    rep = bias_report(df, max_images=300)
    assert rep["metadata_only_bal_acc_before_fix"] > 0.9  # toy data has the GenImage shortcut
    assert rep["metadata_only_bal_acc_after_fix"] < 0.65
    fixed = BiasFix()(Image.new("RGB", (64, 64)), config.AI, "PNG")
    assert fixed.format == "JPEG"
    untouched = BiasFix()(Image.new("RGB", (64, 64)), config.REAL, "JPEG")
    assert untouched.format is None


def test_transforms_and_perturbations():
    img = Image.new("RGB", (300, 200), (10, 120, 30))
    for level in ("none", "basic", "strong"):
        assert build_train_transform(level, 96)(img).shape == (3, 96, 96)
    assert build_eval_transform(96)(img).shape == (3, 96, 96)
    assert perturb(img, "downscale", 0.5).size == (150, 100)
    for kind, lv in (("jpeg", 30), ("blur", 2.0), ("noise", 0.05)):
        assert perturb(img, kind, lv).size == img.size


def test_folder_manifest(tmp_path):
    for sub, color in (("own/real", (0, 0, 0)), ("own/fake", (255, 255, 255))):
        (tmp_path / sub).mkdir(parents=True)
        Image.new("RGB", (32, 32), color).save(tmp_path / sub / "a.png")
    df = manifest_from_folders(tmp_path)
    assert sorted(df.label.tolist()) == [0, 1]


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("name,kw", [("cnn", {}), ("resnet18", {}), ("efficientnet_b0", {}),
                                     ("vit_tiny", {}), ("swin_t", {}),
                                     ("clip_linear", {"clip_arch": "ViT-B-32"}), ("dual_branch", {})])
def test_models_forward_and_gradcam(name, kw):
    from src.gradcam import explain
    from src.models import build_model

    m = build_model(name, pretrained=False, **kw).eval()
    assert m(torch.randn(2, 3, 224, 224)).shape == (2, 2)
    overlay, heat = explain(m, Image.new("RGB", (240, 260), (90, 90, 160)))
    assert heat.shape == (224, 224) and overlay.size == (224, 224)


def test_clip_backbone_is_frozen():
    from src.models import build_model

    m = build_model("clip_linear", pretrained=False, clip_arch="ViT-B-32")
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("head") for n in trainable)


# ------------------------------------------------------------------ training + evaluation
def test_training_outputs(trained_run):
    run_dir = Path(trained_run["checkpoint"]).parent
    for f in ("best.pt", "history.csv", "curves.png", "summary.json", "split.csv"):
        assert (run_dir / f).exists(), f
    assert {"test_in", "test_cross"} <= set(trained_run["test"])


def test_checkpoint_roundtrip(trained_run):
    from src.checkpoint import load_checkpoint

    model, ckpt = load_checkpoint(trained_run["checkpoint"])
    assert ckpt["arch"] == "cnn" and not model.training


def test_full_report(trained_run, tmp_path):
    from src.evaluate import compare_reports, full_report

    run_dir = Path(trained_run["checkpoint"]).parent
    rep = full_report(trained_run["checkpoint"], run_dir / "split.csv", tmp_path / "eval",
                      max_robust_images=40, num_workers=0)
    for f in ("metrics.json", "predictions.csv", "per_generator.csv", "roc.png", "robustness.png"):
        assert (tmp_path / "eval" / f).exists(), f
    assert 0 <= rep["sets"]["test_cross"]["accuracy"] <= 1
    tab = compare_reports([tmp_path / "eval"], tmp_path / "cmp")
    assert len(tab) == 1


def test_optuna_tuning(toy_manifest, tmp_path):
    from src.tune import tune

    study = tune(toy_manifest, "cnn", n_trials=2, epochs=1, out_root=tmp_path, num_workers=0,
                 extra_cfg={"img_size": 48, "pretrained": False})
    assert len(study.trials) == 2 and (tmp_path / "cnn" / "best_params.json").exists()


# ------------------------------------------------------------------ app
def test_provenance_detects_sd_metadata():
    from PIL.PngImagePlugin import PngInfo
    from src.provenance import provenance_check

    info = PngInfo()
    info.add_text("parameters", "a cat, Steps: 20, Sampler: Euler a, Model: stable diffusion v1.5")
    buf = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buf, "PNG", pnginfo=info)
    res = provenance_check(buf.getvalue())
    assert res["verdict"].startswith("Likely AI")
    plain = io.BytesIO()
    Image.new("RGB", (16, 16)).save(plain, "JPEG")
    assert provenance_check(plain.getvalue())["verdict"].startswith("Nothing about its origin")


def test_api(model_dir, sample_bytes, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    import app.api as api

    api._predictor = None
    client = TestClient(api.app)
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["models"] == ["tiny_cnn"]

    r = client.post("/predict?explain=true", files={"file": ("x.png", sample_bytes, "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] in ("Real", "AI-generated", "Uncertain")
    assert abs(body["prob_ai"] + body["prob_real"] - 1) < 1e-3
    assert body["heatmap_png_base64"] and "provenance" in body

    assert client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 415
    assert client.post("/predict", files={"file": ("x.png", b"notanimage", "image/png")}).status_code == 400
    b = client.post("/predict/batch", files=[("files", ("a.png", sample_bytes, "image/png"))] * 2)
    assert len(b.json()["results"]) == 2
    rb = client.post("/robustness?kind=jpeg", files={"file": ("x.png", sample_bytes, "image/png")})
    assert len(rb.json()["results"]) == len(config.ROBUSTNESS_LEVELS["jpeg"])


def test_api_without_models(tmp_path, monkeypatch, sample_bytes):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    import app.api as api

    api._predictor = None
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "no_model"
    assert client.post("/predict", files={"file": ("x.png", sample_bytes, "image/png")}).status_code == 503
    api._predictor = None


def test_divergence_is_recorded_not_crash(toy_manifest, tmp_path):
    from src.train import train

    s = train({"model": "cnn", "pretrained": False, "epochs": 3, "batch_size": 16, "lr": 1e6,
               "optimizer": "sgd", "use_bn": False, "img_size": 48, "num_workers": 0, "warmup_epochs": 0},
              toy_manifest, out_dir=tmp_path, run_name="boom", verbose=False)
    assert s["diverged"] and s["epochs_run"] <= 3


def test_finished_runs_are_skipped(trained_run, toy_manifest):
    import time
    from src.train import train

    run_dir = Path(trained_run["checkpoint"]).parent
    t = time.time()
    again = train(trained_run["config"], toy_manifest, out_dir=run_dir.parent, run_name=run_dir.name,
                  verbose=False)
    assert time.time() - t < 2 and again["best_val_auc"] == trained_run["best_val_auc"]


def test_suite_survives_a_diverging_run(toy_manifest, tmp_path, monkeypatch):
    import src.experiments as E

    monkeypatch.setitem(E.SUITES, "tiny_lr", ("lr", [
        {"model": "cnn", "pretrained": False, "use_bn": False, "optimizer": "sgd", "lr": 1e6, "warmup_epochs": 0},
        {"model": "cnn", "pretrained": False, "lr": 1e-3}]))
    df = E.run_suite("tiny_lr", toy_manifest, epochs=1, out_root=tmp_path,
                     overrides={"img_size": 48, "batch_size": 16}, num_workers=0)
    assert len(df) == 2 and df.diverged.tolist() == [True, False]
    assert (tmp_path / "tiny_lr" / "results.png").exists()


def test_half_storage_keeps_predictions_and_gradcam():
    from src.gradcam import explain
    from src.lowmem import enable_half_storage
    from src.models import build_model

    torch.manual_seed(0)
    m = build_model("clip_linear", pretrained=False, clip_arch="ViT-B-32").eval()
    x = torch.randn(3, 3, 224, 224)
    with torch.no_grad():
        ref = torch.softmax(m(x), 1)
    enable_half_storage(m)
    with torch.no_grad():
        out = torch.softmax(m(x), 1)
    assert (ref - out).abs().max() < 1e-3
    assert any(p.dtype == torch.float16 for p in m.parameters())
    _, heat = explain(m, Image.new("RGB", (256, 256), (40, 90, 160)))
    assert heat.shape == (224, 224)


def test_app_input_normalisation_matches_training():
    from src.inference import load_image, to_model_input

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 200, 30)).save(buf, "PNG")
    png = load_image(buf.getvalue())
    assert png.format == "PNG" and to_model_input(png).format == "JPEG"
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 200, 30)).save(buf, "JPEG")
    jpg = load_image(buf.getvalue())
    assert to_model_input(jpg) is jpg
