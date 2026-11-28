"""Shared fixtures: a tiny toy dataset and a tiny trained model, built once."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def toy_manifest(tmp_path_factory):
    out = tmp_path_factory.mktemp("toy")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic_data.py"),
                    "--out", str(out), "--n", "40"], check=True, capture_output=True)
    return out / "manifest.csv"


@pytest.fixture(scope="session")
def trained_run(toy_manifest, tmp_path_factory):
    from src.train import train

    out = tmp_path_factory.mktemp("runs")
    summary = train({"model": "cnn", "pretrained": False, "epochs": 2, "batch_size": 16, "lr": 1e-3,
                     "img_size": 64, "num_workers": 0, "augment": "basic"},
                    toy_manifest, out_dir=out, run_name="tiny", verbose=False)
    return summary


@pytest.fixture(scope="session")
def model_dir(trained_run, tmp_path_factory):
    import shutil

    d = tmp_path_factory.mktemp("models")
    shutil.copy(trained_run["checkpoint"], d / "tiny_cnn.pt")
    return d


@pytest.fixture
def sample_bytes(toy_manifest):
    df = pd.read_csv(toy_manifest)
    return Path(df[df.label == 1].iloc[0].filepath).read_bytes()
