"""Offline preprocessing: every photo is processed once and saved as a 224x224 PNG.

Pipeline for one image (see the table in the project specification):

1. Crop the black border    - keep the bounding box of pixels brighter than ~7
   (+ pad to a square)      - keeps the round retina round before resizing
2. Resize to 224x224        - ``cv2.INTER_AREA`` (best for shrinking)
3. Circle mask              - zero everything outside the retina circle
4. Ben Graham lighting fix  - ``4*img - 4*GaussianBlur(img, sigma=10) + 128``
   (or CLAHE, or nothing)     then mask again so the background stays black
5. Save as PNG              - ``data/processed/<dataset>_<variant>/<id>.png``

Steps 6-8 (pixel scaling, augmentation, class weights) happen at training
time, in ``models.py`` and ``data.py``.

While the raw photo is in memory we also measure its quality (blur,
brightness, over-exposure, retina area) and a 64-bit difference hash for the
duplicate check. These go into ``data/processed/<dataset>_meta.csv`` so EDA
and the quality gate never need to re-read the large raw files.

Run:  python -m src.preprocess [--dataset aptos|idrid|all] [--ablation] [--force]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import config


# --------------------------------------------------------------------------
# Single-image steps
# --------------------------------------------------------------------------
def read_rgb(path) -> np.ndarray:
    """Read an image file as an RGB uint8 array; raise ``ValueError`` if unreadable."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable or corrupt image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def crop_black_border(image: np.ndarray, threshold: int = config.CROP_THRESHOLD) -> np.ndarray:
    """Step 1: keep only the bounding box of pixels brighter than ``threshold``.

    The black background carries no information and its size differs between
    cameras. If the whole image is dark, it is returned unchanged.
    """
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    rows = np.where((grey > threshold).any(axis=1))[0]
    cols = np.where((grey > threshold).any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return image
    return image[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def pad_to_square(image: np.ndarray) -> np.ndarray:
    """Pad with black so height == width, keeping the retina centred.

    Many APTOS photos cut off the top and bottom of the retina; resizing them
    straight to a square would squash the circle into an oval.
    """
    h, w = image.shape[:2]
    size = max(h, w)
    top, left = (size - h) // 2, (size - w) // 2
    return cv2.copyMakeBorder(image, top, size - h - top, left, size - w - left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def resize(image: np.ndarray, size: int = config.IMG_SIZE) -> np.ndarray:
    """Step 2: resize to ``size`` x ``size`` with area interpolation."""
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def circle_mask(size: int, shrink: int = 0) -> np.ndarray:
    """Return a ``size`` x ``size`` uint8 mask: 1 inside the retina circle, 0 outside."""
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (size // 2, size // 2), size // 2 - shrink, 1, thickness=-1)
    return mask


def apply_circle_mask(image: np.ndarray) -> np.ndarray:
    """Step 3: zero every pixel outside the retina circle (removes corner artefacts)."""
    mask = circle_mask(image.shape[0])
    return image * mask[:, :, None]


def retina_mask(image: np.ndarray, threshold: int = config.CROP_THRESHOLD) -> np.ndarray:
    """Return a uint8 mask (1 = retina) of the non-black pixels inside the circle.

    Many photos (all of IDRiD, many APTOS ones) cut the retina flat at the top
    and bottom, so the circle alone still contains black bands. A small
    closing fills dark specks inside the retina so they are not masked out.
    """
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = (grey > threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask * circle_mask(image.shape[0])


def ben_graham(image: np.ndarray, sigma: float = config.BEN_GRAHAM_SIGMA) -> np.ndarray:
    """Step 4: subtract the local average colour: ``4*img - 4*local_average + 128``.

    This evens out lighting and colour differences between cameras and makes
    small lesions stand out against the background. The local average is taken
    over retina pixels only (blur of the masked image divided by blur of the
    mask). A plain blur would mix in the black background near the edge and
    leave a dark ring there, the "boundary effect" Graham removed by clipping
    to 90% of the radius; at 224 px that clip would cost too much retina, and
    it would not handle retinas cut flat at the top and bottom. The result is
    then masked to the retina, so the background stays black instead of grey.
    """
    mask = retina_mask(image).astype(np.float32)
    pixels = image.astype(np.float32)
    weight = cv2.GaussianBlur(mask, (0, 0), sigma)[:, :, None]
    local_average = cv2.GaussianBlur(pixels * mask[:, :, None], (0, 0), sigma) / np.maximum(weight, 1e-3)
    result = np.clip(4 * pixels - 4 * local_average + 128, 0, 255) * mask[:, :, None]
    return result.astype(np.uint8)


def apply_clahe(image: np.ndarray) -> np.ndarray:
    """Optional alternative to step 4: contrast-limited histogram equalisation on lightness."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=config.CLAHE_CLIP_LIMIT, tileGridSize=config.CLAHE_TILE_GRID)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def difference_hash(image: np.ndarray) -> str:
    """64-bit difference hash (dHash) as hex; identical photos give identical hashes.

    The image is shrunk to 9x8 grey pixels and each bit records whether a pixel
    is brighter than its right-hand neighbour, so re-saved or slightly
    re-compressed copies of the same photo still match.
    """
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(grey, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def standardise(image: np.ndarray) -> np.ndarray:
    """Steps 1-3: crop the border, pad to a square, resize and mask."""
    image = crop_black_border(image)
    image = pad_to_square(image)
    image = resize(image)
    return apply_circle_mask(image)


def preprocess_image(source, use_ben_graham: bool = None, use_clahe: bool = None) -> np.ndarray:
    """Run the full preprocessing pipeline on one image.

    Args:
        source: path to an image file, or an RGB uint8 array (e.g. an upload in the app).
        use_ben_graham: apply step 4; defaults to ``config.USE_BEN_GRAHAM``.
        use_clahe: use CLAHE instead of Ben Graham; defaults to ``config.USE_CLAHE``.

    Returns:
        224x224x3 RGB uint8 array, ready to be saved or fed to a model.
    """
    if use_ben_graham is None:
        use_ben_graham = config.USE_BEN_GRAHAM
    if use_clahe is None:
        use_clahe = config.USE_CLAHE

    image = read_rgb(source) if isinstance(source, (str, Path)) else np.asarray(source, dtype=np.uint8)
    image = standardise(image)
    if use_clahe:
        image = apply_clahe(image)
    elif use_ben_graham:
        image = ben_graham(image)
    return apply_circle_mask(image)   # mask again: Ben Graham turns the black corners grey


def preprocessing_steps(source) -> dict:
    """Return every intermediate image of the pipeline (used for the report figure)."""
    raw = read_rgb(source) if isinstance(source, (str, Path)) else np.asarray(source, dtype=np.uint8)
    cropped = pad_to_square(crop_black_border(raw))
    resized = resize(cropped)
    masked = apply_circle_mask(resized)
    graham = apply_circle_mask(ben_graham(masked))
    return {"1. Original": raw, "2. Cropped + padded": cropped, "3. Resized 224": resized,
            "4. Circle mask": masked, "5. Ben Graham": graham}


# --------------------------------------------------------------------------
# Whole-folder processing
# --------------------------------------------------------------------------
def _process_one(job: tuple) -> dict:
    """Worker: preprocess one image, save its PNG(s) and return its metadata row.

    ``job`` is ``(image_id, raw_path, [(out_path, use_ben_graham), ...], force)``.
    Runs in a separate process, so it must only use picklable arguments.
    """
    from src.quality import compute_quality_metrics   # local import avoids a circular import

    image_id, raw_path, outputs, force = job
    row = {"id_code": image_id}
    try:
        raw = read_rgb(raw_path)
    except ValueError:
        row["readable"] = False
        return row

    row.update({"readable": True, "width": raw.shape[1], "height": raw.shape[0]})
    row.update(compute_quality_metrics(raw))
    base = standardise(raw)                     # steps 1-3 are shared by every variant
    row["dhash"] = difference_hash(base)

    for out_path, use_bg in outputs:
        if force or not Path(out_path).exists():
            if config.USE_CLAHE:
                final = apply_circle_mask(apply_clahe(base))
            elif use_bg:
                final = apply_circle_mask(ben_graham(base))
            else:
                final = base
            cv2.imwrite(str(out_path), cv2.cvtColor(final, cv2.COLOR_RGB2BGR))
    return row


def preprocess_folder(df: pd.DataFrame, dataset: str, variants=(None,), force: bool = False) -> pd.DataFrame:
    """Preprocess every image listed in ``df`` and save PNGs plus a metadata CSV.

    Args:
        df: needs columns ``id_code`` and ``path`` (raw image path).
        dataset: ``"aptos"`` or ``"idrid"``; names the output folders.
        variants: Ben Graham settings to build; ``None`` means ``config.USE_BEN_GRAHAM``.
            ``(True, False)`` builds both folders for the ablation study.
        force: overwrite PNGs that already exist.

    Returns:
        The metadata table (one row per image), also saved to
        ``data/processed/<dataset>_meta.csv``.
    """
    config.ensure_dirs()
    out_dirs = []
    for use_bg in variants:
        folder = config.processed_dir(dataset, use_bg)
        folder.mkdir(parents=True, exist_ok=True)
        out_dirs.append((folder, config.USE_BEN_GRAHAM if use_bg is None else use_bg))

    meta_path = config.PROCESSED_DIR / f"{dataset}_meta.csv"
    all_done = meta_path.exists() and not force and all(
        (folder / f"{i}.png").exists() for folder, _ in out_dirs for i in df["id_code"])
    if all_done:
        print(f"{dataset}: all {len(df)} images already processed, skipping.")
        return pd.read_csv(meta_path)

    jobs = [(row.id_code, str(row.path),
             [(str(folder / f"{row.id_code}.png"), use_bg) for folder, use_bg in out_dirs], force)
            for row in df.itertuples(index=False)]

    with ProcessPoolExecutor(max_workers=config.NUM_WORKERS) as pool:
        rows = list(tqdm(pool.map(_process_one, jobs, chunksize=8), total=len(jobs),
                         desc=f"Preprocessing {dataset}"))

    meta = pd.DataFrame(rows).merge(df[["id_code", "diagnosis"]], on="id_code", how="left")
    meta.to_csv(meta_path, index=False)
    n_bad = int((~meta["readable"]).sum())
    print(f"{dataset}: {len(meta) - n_bad} images saved to {[str(f) for f, _ in out_dirs]}, "
          f"{n_bad} unreadable.")
    return meta


def main() -> None:
    """Command-line entry point."""
    from src.data import load_metadata   # local import: data.py imports this module too

    parser = argparse.ArgumentParser(description="Preprocess fundus photos to 224x224 PNGs.")
    parser.add_argument("--dataset", choices=["aptos", "idrid", "all"], default="all")
    parser.add_argument("--ablation", action="store_true",
                        help="build both the Ben Graham and the plain folders (experiment E3)")
    parser.add_argument("--force", action="store_true", help="overwrite existing PNGs")
    args = parser.parse_args()

    variants = (True, False) if args.ablation else (None,)
    datasets = ["aptos", "idrid"] if args.dataset == "all" else [args.dataset]
    for name in datasets:
        preprocess_folder(load_metadata(name), name, variants=variants, force=args.force)


if __name__ == "__main__":
    main()
