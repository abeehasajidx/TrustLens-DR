"""Fetch the datasets through their APIs, so nobody downloads anything by hand.

* APTOS 2019 (default): Hugging Face mirror that is an exact copy of the
  Kaggle competition files (``train.csv`` + ``train_images/``). Only the
  labelled training part is fetched; no account or token is needed.
* APTOS 2019 (fallback, or ``APTOS_SOURCE=kaggle``): Kaggle API
  (``kagglehub``). Needs ``KAGGLE_API_TOKEN`` in ``.env`` and the competition
  rules accepted once on kaggle.com (Kaggle asks for account verification).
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
    folder, an earlier download in ``data/raw/aptos/``, then the API chosen by
    ``config.APTOS_SOURCE`` (Hugging Face by default, Kaggle as the fallback).
    """
    if config.APTOS_DIR_OVERRIDE:
        return Path(config.APTOS_DIR_OVERRIDE)
    if config.KAGGLE_INPUT_APTOS.exists():          # running inside a Kaggle notebook
        return config.KAGGLE_INPUT_APTOS

    local = config.RAW_DIR / "aptos"
    if _aptos_complete(local):                      # already downloaded earlier
        return _find_aptos_root(local)

    if config.APTOS_SOURCE == "kaggle":
        return _aptos_from_kaggle()
    try:
        return _aptos_from_huggingface(local)
    except Exception as error:                      # mirror unreachable: try Kaggle instead
        print(f"Hugging Face download failed ({error}); trying the Kaggle API...")
        return _aptos_from_kaggle()


def _aptos_complete(folder: Path) -> bool:
    """True when ``folder`` holds train.csv and an image for every row in it."""
    try:
        root = _find_aptos_root(folder)
    except FileNotFoundError:
        return False
    ids = pd.read_csv(root / "train.csv")["id_code"]
    return all((root / "train_images" / f"{i}.png").exists() for i in ids)


def _aptos_from_huggingface(local: Path) -> Path:
    """Download train.csv and the 3,662 training images from the Hugging Face mirror.

    Interrupted downloads resume: files already on disk are skipped.
    """
    from huggingface_hub import snapshot_download

    print(f"Fetching APTOS 2019 from Hugging Face ({config.APTOS_HF_REPO}), training images only...")
    snapshot_download(config.APTOS_HF_REPO, repo_type="dataset", local_dir=local,
                      allow_patterns=["data/train.csv", "data/train_images/*"], max_workers=8)
    root = _find_aptos_root(local)
    if not _aptos_complete(local):
        raise RuntimeError("APTOS download incomplete; run the command again to resume.")
    return root


def _aptos_from_kaggle() -> Path:
    """Download the competition files with the Kaggle API (cached by kagglehub)."""
    import kagglehub  # imported here so the rest of the code works without it

    print("Fetching APTOS 2019 through the Kaggle API (several GB the first time)...")
    return _find_aptos_root(Path(kagglehub.competition_download(config.APTOS_COMPETITION)))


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
        _make_idrid_ids_unique(labels_csv)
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
        rows.append({"id_code": f"{split}_{image_id}", "diagnosis": int(record.label),
                     "split": split, "path": str(file_path.relative_to(out_dir.parent))})
    return rows


def _make_idrid_ids_unique(labels_csv: Path) -> None:
    """Prefix IDRiD ids with their split (``train_IDRiD_001``, ``test_IDRiD_001``).

    IDRiD numbers its train photos IDRiD_001-413 and its test photos
    IDRiD_001-103 again, so the plain file names clash: processed PNGs,
    quality metadata and predictions are all keyed by ``id_code`` and a test
    photo would overwrite the train photo with the same number. Copies
    unpacked before this fix are repaired in place; the raw files keep their
    original names.
    """
    labels = pd.read_csv(labels_csv)
    if labels["id_code"].is_unique:
        return
    prefix = labels["split"] + "_"
    already = labels["id_code"].str.startswith(("train_", "test_"))
    labels.loc[~already, "id_code"] = prefix[~already] + labels.loc[~already, "id_code"]
    labels.to_csv(labels_csv, index=False)
    print(f"Made IDRiD ids unique by prefixing their split ({labels_csv})")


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
