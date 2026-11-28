"""
Google Colab helpers: keep the dataset on Google Drive as ONE archive file
and unpack it to Colab's fast local disk at the start of every session.

Why: Colab's local disk is fast but wiped when the session ends; Google
Drive is permanent but very slow with tens of thousands of small files.
One .tar on Drive + unpacking to /content takes ~1-2 minutes.
"""

import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pandas as pd


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def gpu_info() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip() or "no GPU"
    except FileNotFoundError:
        return "no GPU"


def prepare_dataset(name: str, local_root: str, drive_cache_dir: str, build_fn) -> pd.DataFrame:
    """
    Make `local_root/name/manifest.csv` exist, as fast as possible:
      1. already on local disk          -> use it
      2. archive on Drive               -> unpack it (fast)
      3. nothing yet                    -> build_fn(out_dir) downloads it,
                                           then archive it to Drive for next time
    build_fn: callable(out_dir) -> DataFrame (e.g. data_prep.export_tiny_genimage)
    """
    local = Path(local_root) / name
    archive = Path(drive_cache_dir) / f"{name}.tar"
    manifest = local / "manifest.csv"

    if manifest.exists():
        print(f"[data] using local copy {local}")
    elif archive.exists():
        print(f"[data] unpacking {archive} ...")
        local.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            tar.extractall(local.parent, filter="data")
    else:
        print(f"[data] first run: downloading {name} (only happens once)")
        build_fn(str(local))
        archive.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path("/content") / f"{name}.tar" if in_colab() else archive.with_suffix(".tmp")
        print(f"[data] archiving to {archive} for future sessions ...")
        with tarfile.open(tmp, "w") as tar:
            tar.add(local, arcname=name)
        shutil.move(str(tmp), archive)
    df = pd.read_csv(manifest)
    # manifests store absolute paths; point them at this machine's copy
    df = relink(df, name, local_root)
    print(f"[data] {len(df)} images ready in {local}")
    return df


def relink(df: pd.DataFrame, name: str, local_root: str) -> pd.DataFrame:
    """Rewrite filepaths so everything after the `name` folder is kept and
    re-rooted under local_root/name (handles moving data between machines)."""
    def fix(p):
        parts = Path(p).parts
        if name not in parts:
            return p
        i = len(parts) - 1 - parts[::-1].index(name)
        return str(Path(local_root, *parts[i:]))
    out = df.copy()
    out["filepath"] = out.filepath.map(fix)
    return out


def copy_to_drive(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if Path(src).is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy(src, dst)
    return dst


def free_disk_gb(path="/content") -> float:
    p = path if os.path.exists(path) else "/"
    return shutil.disk_usage(p).free / 1e9
