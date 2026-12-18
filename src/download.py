"""Fetch the datasets through their APIs, so nobody downloads anything by hand.

* APTOS 2019: Kaggle API (``kagglehub``). Needs a Kaggle token in
  ``~/.kaggle/access_token`` (or the ``KAGGLE_API_TOKEN`` variable) and the
  competition rules accepted once on kaggle.com. The files are cached by
  kagglehub, so a second call returns instantly.
* IDRiD (Disease Grading): Hugging Face mirror of the IEEE DataPort release
  (CC-BY-4.0). Two Parquet files are fetched with ``huggingface_hub`` and
  unpacked into ``data/raw/idrid/{train,test}/``.

Both functions first look for a local copy (environment variable or the
Kaggle-notebook input folder) and only call the API when none exists.

Run:  python -m src.download --dataset all
"""

import argparse
import io
from pathlib import Path

import pandas as pd

import config


def get_aptos_dir() -> Path:
    """Return the folder that holds APTOS ``train.csv`` and ``train_images/``.

    Order of preference: ``APTOS_DIR`` variable, the Kaggle notebook input
    folder, then a (cached) download through the Kaggle API.
    """
    if config.APTOS_DIR_OVERRIDE:
        return Path(config.APTOS_DIR_OVERRIDE)
    if config.KAGGLE_INPUT_APTOS.exists():          # running inside a Kaggle notebook
        return config.KAGGLE_INPUT_APTOS

    import kagglehub  # imported here so the rest of the code works without it

    print("Fetching APTOS 2019 through the Kaggle API (several GB the first time)...")
    path = Path(kagglehub.competition_download(config.APTOS_COMPETITION))
    return _find_aptos_root(path)


def _find_aptos_root(path: Path) -> Path:
    """Find the folder containing ``train.csv`` inside a downloaded tree."""
    if (path / "train.csv").exists():
        return path
    matches = sorted(path.rglob("train.csv"))
    if not matches:
        raise FileNotFoundError(f"No train.csv found under {path}")
    return matches[0].parent


def get_idrid_dir() -> Path:
    """Return the folder holding IDRiD as ``{train,test}/`` images plus ``labels.csv``.

    Uses ``IDRID_DIR`` when set, otherwise downloads the Hugging Face mirror
    once and unpacks it into ``data/raw/idrid/``.
    """
    if config.IDRID_DIR_OVERRIDE:
        return Path(config.IDRID_DIR_OVERRIDE)

    out_dir = config.RAW_DIR / "idrid"
    labels_csv = out_dir / "labels.csv"
    if labels_csv.exists():                          # already unpacked earlier
        return out_dir

    from huggingface_hub import hf_hub_download, list_repo_files

    print("Fetching IDRiD (Disease Grading) from Hugging Face...")
    parquet_files = [f for f in list_repo_files(config.IDRID_HF_REPO, repo_type="dataset")
                     if f.endswith(".parquet")]
    rows = []
    for remote_name in parquet_files:
        split = "train" if "train" in Path(remote_name).name else "test"
        local = hf_hub_download(config.IDRID_HF_REPO, remote_name, repo_type="dataset")
        rows += _unpack_parquet(Path(local), out_dir / split, split)

    pd.DataFrame(rows).to_csv(labels_csv, index=False)
    print(f"IDRiD ready: {len(rows)} images in {out_dir}")
    return out_dir


def _unpack_parquet(parquet_path: Path, out_dir: Path, split: str) -> list:
    """Write every image stored in one Parquet file to disk and return its label rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(parquet_path)
    rows = []
    for i, record in enumerate(table.itertuples(index=False)):
        image = record.image                          # dict with raw "bytes" and original "path"
        original_name = Path(image.get("path") or "").stem
        image_id = original_name or f"idrid_{split}_{i:03d}"
        suffix = _guess_suffix(image["bytes"])
        file_path = out_dir / f"{image_id}{suffix}"
        file_path.write_bytes(image["bytes"])
        rows.append({"id_code": image_id, "diagnosis": int(record.label),
                     "split": split, "path": str(file_path.relative_to(out_dir.parent))})
    return rows


def _guess_suffix(data: bytes) -> str:
    """Pick a file extension from the image's magic bytes."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    from PIL import Image                              # fallback: ask Pillow
    return "." + Image.open(io.BytesIO(data)).format.lower()


def main() -> None:
    """Command-line entry point: fetch one or both datasets."""
    parser = argparse.ArgumentParser(description="Fetch datasets through their APIs.")
    parser.add_argument("--dataset", choices=["aptos", "idrid", "all"], default="all")
    args = parser.parse_args()

    config.ensure_dirs()
    if args.dataset in ("aptos", "all"):
        print("APTOS folder:", get_aptos_dir())
    if args.dataset in ("idrid", "all"):
        print("IDRiD folder:", get_idrid_dir())


if __name__ == "__main__":
    main()
