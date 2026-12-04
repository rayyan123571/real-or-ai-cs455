"""Upload safety, label mapping, calibration and model-pinning checks for the
web app and API (fast, no trained model needed).

    pytest -q tests/test_app_safety.py
"""

import io
import sys
from pathlib import Path

import pytest
from PIL import Image

from src import config, inference
from src.inference import ImageRejected, load_image, to_model_input, verdict_from_prob

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))


def _img_bytes(fmt, size=(64, 64), mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, size, (30, 120, 200) if mode == "RGB" else 128).save(buf, fmt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP", "BMP"])
def test_supported_formats_decode_to_rgb(fmt):
    img = load_image(_img_bytes(fmt))
    assert img.mode == "RGB" and img.size == (64, 64) and img.format == fmt


def test_rgba_png_is_flattened_on_white():
    buf = io.BytesIO()
    Image.new("RGBA", (40, 40), (255, 0, 0, 0)).save(buf, "PNG")
    img = load_image(buf.getvalue())
    assert img.mode == "RGB" and img.getpixel((5, 5)) == (255, 255, 255)


@pytest.mark.parametrize("fmt", ["GIF", "TIFF"])
def test_unsupported_formats_are_rejected(fmt):
    with pytest.raises(ImageRejected, match="supported image"):
        load_image(_img_bytes(fmt, mode="L" if fmt == "GIF" else "RGB"))


def test_non_image_and_empty_bytes_are_rejected():
    with pytest.raises(ImageRejected):
        load_image(b"%PDF-1.7 not an image")
    with pytest.raises(ImageRejected):
        load_image(b"")


def test_truncated_file_is_rejected():
    data = _img_bytes("PNG", size=(300, 300))
    with pytest.raises(ImageRejected, match="damaged|supported"):
        load_image(data[: len(data) // 3])


def test_tiny_image_is_rejected():
    with pytest.raises(ImageRejected, match="pixels"):
        load_image(_img_bytes("PNG", size=(16, 16)))


def test_decompression_bomb_is_rejected(monkeypatch):
    monkeypatch.setattr(inference, "MAX_PIXELS", 1000)
    try:
        with pytest.raises(ImageRejected, match="too large"):
            load_image(_img_bytes("PNG", size=(100, 100)))
    finally:
        Image.MAX_IMAGE_PIXELS = 40_000_000


def test_png_is_normalised_to_jpeg_like_training_and_jpeg_passes_through():
    png = load_image(_img_bytes("PNG"))
    assert to_model_input(png).format == "JPEG"
    jpg = load_image(_img_bytes("JPEG"))
    assert to_model_input(jpg) is jpg


def test_class_mapping_and_verdict_thresholds():
    assert config.CLASS_NAMES == ["Real", "AI-generated"]  # index 1 = AI, used by softmax[:, 1]
    assert verdict_from_prob(0.9) == "AI-generated" and verdict_from_prob(0.65) == "AI-generated"
    assert verdict_from_prob(0.1) == "Real" and verdict_from_prob(0.35) == "Real"
    assert verdict_from_prob(0.5) == "Uncertain"


def test_calibration_is_monotonic_and_only_for_listed_models():
    p = inference.Predictor.__new__(inference.Predictor)
    p.calibration, p.default = dict(config.CALIBRATION), "clip_vitl14"
    xs = [0.01, 0.2, 0.4745, 0.5, 0.8, 0.99]
    ys = [p.calibrate(x, "clip_vitl14") for x in xs]
    assert ys == sorted(ys) and all(0 < y < 1 for y in ys)
    assert abs(p.calibrate(0.4745, "clip_vitl14") - 0.5) < 1e-3  # decision point of the calibrated model
    assert p.calibrate(0.3, "efficientnet_b0") == 0.3


def test_model_download_refuses_a_checksum_mismatch(tmp_path, monkeypatch):
    import huggingface_hub

    def fake_list(repo, revision=None):
        assert revision == config.MODEL_REPO_REVISION
        return ["clip_vitl14.pt"]

    def fake_download(repo, f, revision=None, local_dir=None):
        (Path(local_dir) / f).write_bytes(b"not the evaluated model")

    monkeypatch.setattr(huggingface_hub, "list_repo_files", fake_list)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    with pytest.raises(RuntimeError, match="checksum"):
        inference.download_models(tmp_path, "someone/repo")
    assert not (tmp_path / "clip_vitl14.pt").exists()


def test_app_upload_validation_and_link_safety():
    ui = pytest.importorskip("ui")
    with pytest.raises(ImageRejected, match="limit"):
        ui.validate(b"\xff" * (ui.MAX_MB * 1024 * 1024 + 1))
    with pytest.raises(ImageRejected, match="empty"):
        ui.validate(b"")
    for url in ["ftp://example.com/a.png", "file:///etc/passwd", "http://127.0.0.1/a.png",
                "http://169.254.169.254/latest/meta-data", "http://localhost:8501/"]:
        with pytest.raises(ImageRejected):
            ui.fetch_url(url)


def test_result_card_states_both_probabilities_and_disclaimer():
    ui = pytest.importorskip("ui")
    html = ui.result_html({"label": "Uncertain", "prob_ai": 0.55, "prob_real": 0.45, "calibrated": True})
    assert "UNCERTAIN" in html and "55%" in html and "45%" in html
    assert "Low confidence" in html and "not proof" in html
    html = ui.result_html({"label": "Real", "prob_ai": 0.03, "prob_real": 0.97, "calibrated": True})
    assert "REAL IMAGE" in html and "97%" in html and "Low confidence" not in html


def test_modern_head_architecture_and_conventions():
    import torch
    from src.models import build_model

    m = build_model("commfor_modern", pretrained=False, commfor_size=384, modern_hidden=8).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, 384, 384))
    assert out.shape == (2, 2) and torch.all(out[:, 0] == 0)  # softmax(...)[:, 1] == sigmoid(head logit)
    assert config.DEFAULT_MODEL == "realorai_modern"
    assert config.MODERN_HEAD["sha256"] != config.EXTRA_MODELS["commfor_vits384.pt"]["sha256"]


def test_modern_head_file_matches_its_pinned_checksum():
    from src.inference import _sha256

    assert _sha256(config.MODERN_HEAD["head_json"]) == config.MODERN_HEAD["sha256"]
