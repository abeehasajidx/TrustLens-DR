"""Data loading, duplicate removal, stratified split, class weights and tf.data pipelines.

Main functions (named in the project brief):

* ``load_metadata(dataset)``  -> table of image ids, grades and raw paths
* ``make_splits(df)``         -> stratified 70/15/15 train/val/test (APTOS) or the
                                 official train/test split (IDRiD)
* ``compute_class_weights()`` -> "balanced" weights so rare grades count more
* ``make_dataset(...)``       -> batched, cached, prefetched ``tf.data.Dataset``

The APTOS split is saved to ``data/splits/aptos_split.csv`` and committed to
the repo, so the Mac and the Kaggle GPU notebook always use the same images
and the test set never changes between models.

Run:  python -m src.data      (builds the split, prints a summary, saves data/sample/)
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import config
from src.download import get_aptos_dir, get_idrid_dir


# --------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------
def load_metadata(dataset: str = "aptos") -> pd.DataFrame:
    """Return one row per labelled image: ``id_code``, ``diagnosis`` (0-4), ``path``.

    IDRiD rows also carry ``split`` (its official ``train``/``test`` split).
    In debug mode (``TRUSTLENS_DEBUG=1``) APTOS is cut to a stratified
    200-image subset so every script runs in seconds.
    """
    if dataset == "aptos":
        root = get_aptos_dir()
        df = pd.read_csv(root / "train.csv")
        df["path"] = [str(root / "train_images" / f"{i}.png") for i in df["id_code"]]
        if config.DEBUG:
            df, _ = train_test_split(df, train_size=config.DEBUG_SAMPLES,
                                     stratify=df["diagnosis"], random_state=config.SEED)
    elif dataset == "idrid":
        root = get_idrid_dir()
        df = pd.read_csv(root / "labels.csv")
        df["path"] = [str(root / p) for p in df["path"]]
    else:
        raise ValueError(f"Unknown dataset: {dataset!r} (use 'aptos' or 'idrid')")

    df["diagnosis"] = df["diagnosis"].astype(int)
    return df.reset_index(drop=True)


def load_processed_meta(dataset: str = "aptos") -> pd.DataFrame:
    """Read the per-image metadata written by preprocessing (size, quality, hash)."""
    path = config.PROCESSED_DIR / f"{dataset}_meta.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.preprocess` first.")
    return pd.read_csv(path)


def add_processed_paths(df: pd.DataFrame, dataset: str = "aptos",
                        use_ben_graham: bool = None) -> pd.DataFrame:
    """Add a ``processed_path`` column pointing at each image's 224x224 PNG."""
    folder = config.processed_dir(dataset, use_ben_graham)
    df = df.copy()
    df["processed_path"] = [str(folder / f"{i}.png") for i in df["id_code"]]
    return df


# --------------------------------------------------------------------------
# Duplicates and corrupt files
# --------------------------------------------------------------------------
def find_duplicates(meta: pd.DataFrame) -> pd.DataFrame:
    """Return every image whose difference hash is shared with another image.

    Columns: ``dhash``, ``id_code``, ``diagnosis``, ``group_size`` and
    ``labels_agree`` (False when copies of the same photo carry different grades).
    """
    readable = meta[meta["readable"]]
    groups = readable.groupby("dhash")
    dup = readable[groups["id_code"].transform("size") > 1].copy()
    dup["group_size"] = dup.groupby("dhash")["id_code"].transform("size")
    dup["labels_agree"] = dup.groupby("dhash")["diagnosis"].transform("nunique") == 1
    return dup.sort_values(["dhash", "id_code"])[
        ["dhash", "id_code", "diagnosis", "group_size", "labels_agree"]]


def clean_metadata(df: pd.DataFrame, meta: pd.DataFrame) -> tuple:
    """Drop unreadable files and duplicate photos before splitting.

    For duplicates with the same grade one copy is kept; when the copies carry
    different grades all of them are dropped (the true grade is unknown).
    Removing them *before* the split stops the same photo appearing in both
    train and test, which would inflate the test score.

    Returns:
        (clean_df, report) where report counts what was removed.
    """
    readable_ids = set(meta.loc[meta["readable"], "id_code"])
    dups = find_duplicates(meta)
    conflicting = set(dups.loc[~dups["labels_agree"], "id_code"])
    agreeing = dups[dups["labels_agree"]]
    extra_copies = set(agreeing["id_code"]) - set(agreeing.groupby("dhash")["id_code"].first())

    drop = (set(df["id_code"]) - readable_ids) | conflicting | extra_copies
    report = {"unreadable": len(set(df["id_code"]) - readable_ids),
              "duplicate_copies_removed": len(extra_copies),
              "conflicting_label_duplicates_removed": len(conflicting),
              "kept": int((~df["id_code"].isin(drop)).sum())}
    return df[~df["id_code"].isin(drop)].reset_index(drop=True), report


# --------------------------------------------------------------------------
# Split
# --------------------------------------------------------------------------
def _split_file(dataset: str) -> Path:
    """Location of the saved split (debug runs get their own file)."""
    suffix = "_debug" if config.DEBUG else ""
    return config.SPLITS_DIR / f"{dataset}_split{suffix}.csv"


def make_splits(df: pd.DataFrame, dataset: str = "aptos", rebuild: bool = False) -> tuple:
    """Split the data into ``(train, val, test)`` DataFrames.

    APTOS: stratified 70/15/15 by grade with seed 42, after removing corrupt
    files and duplicate photos. The split is saved once and re-used on every
    later call (pass ``rebuild=True`` to create it again).

    IDRiD: the official 413/103 split; ``val`` is ``None`` because IDRiD is
    only used for external testing and the optional fine-tune.
    """
    if dataset == "idrid":
        return (df[df["split"] == "train"].reset_index(drop=True), None,
                df[df["split"] == "test"].reset_index(drop=True))

    split_path = _split_file(dataset)
    if split_path.exists() and not rebuild:
        saved = pd.read_csv(split_path)
        # merge from the saved file's side so the row order is exactly the saved order
        df = saved[["id_code", "split"]].merge(df, on="id_code", how="inner")
    else:
        try:
            df, report = clean_metadata(df, load_processed_meta(dataset))
            print("Cleaning before split:", report)
        except FileNotFoundError:
            print("Warning: no preprocessing metadata yet, so duplicates were not removed.")

        train, rest = train_test_split(df, train_size=config.TRAIN_FRACTION,
                                       stratify=df["diagnosis"], random_state=config.SEED)
        val_share = config.VAL_FRACTION / (config.VAL_FRACTION + config.TEST_FRACTION)
        val, test = train_test_split(rest, train_size=val_share,
                                     stratify=rest["diagnosis"], random_state=config.SEED)
        df = pd.concat([train.assign(split="train"), val.assign(split="val"),
                        test.assign(split="test")], ignore_index=True)
        split_path.parent.mkdir(parents=True, exist_ok=True)
        df[["id_code", "diagnosis", "split"]].to_csv(split_path, index=False)
        print(f"Saved split to {split_path}")

    parts = [df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")]
    return tuple(parts)


def split_summary(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Images per grade in each part (shows that stratification kept the shares)."""
    table = pd.DataFrame({name: part["diagnosis"].value_counts().sort_index()
                          for name, part in (("train", train), ("val", val), ("test", test))})
    table.index = [f"{g} {config.GRADE_NAMES[g]}" for g in table.index]
    table.loc["Total"] = table.sum()
    return table.fillna(0).astype(int)


# --------------------------------------------------------------------------
# Class weights
# --------------------------------------------------------------------------
def compute_class_weights(labels) -> dict:
    """Return ``{grade: weight}`` with sklearn's "balanced" rule.

    weight = n_images / (n_classes * n_images_of_that_grade), so a mistake on
    a rare grade (1 or 3) costs more than one on the common grade 0.
    """
    labels = np.asarray(labels)
    classes = np.arange(config.NUM_CLASSES)
    present = np.unique(labels)
    weights = compute_class_weight("balanced", classes=present, y=labels)
    lookup = dict(zip(present.tolist(), weights.tolist()))
    return {int(c): float(lookup.get(c, 1.0)) for c in classes}


# --------------------------------------------------------------------------
# tf.data pipeline
# --------------------------------------------------------------------------
def load_png(path, label):
    """Read one processed PNG as a float32 224x224x3 tensor with values 0-255.

    Pixel scaling is done inside each model (Rescaling or preprocess_input),
    because every network expects a different input range.
    """
    import tensorflow as tf

    image = tf.io.decode_png(tf.io.read_file(path), channels=3)
    image = tf.ensure_shape(image, (config.IMG_SIZE, config.IMG_SIZE, 3))
    return tf.cast(image, tf.float32), label


def make_dataset(paths, labels, training: bool = False, head: str = "softmax",
                 class_weights: dict = None, batch_size: int = config.BATCH_SIZE,
                 cache: bool = True):
    """Build a ``tf.data.Dataset`` of (image, label[, sample_weight]) batches.

    Args:
        paths: processed PNG paths.
        labels: integer grades 0-4.
        training: shuffle the data (only for the training set).
        head: ``"softmax"`` gives one-hot labels (needed for label smoothing);
            ``"regression"`` gives the grade as a float.
        class_weights: if given, each image also gets its grade's weight as a
            sample weight (works for both heads, unlike ``fit(class_weight=...)``).
        batch_size: images per batch.
        cache: keep decoded images in RAM after the first epoch.
    """
    import tensorflow as tf

    labels = np.asarray(labels, dtype=np.int32)
    if head == "softmax":
        targets = tf.one_hot(labels, config.NUM_CLASSES)
    elif head == "regression":
        targets = labels.astype(np.float32)
    else:
        raise ValueError(f"Unknown head: {head!r}")

    ds = tf.data.Dataset.from_tensor_slices((list(map(str, paths)), targets))
    ds = ds.map(load_png, num_parallel_calls=tf.data.AUTOTUNE)
    if class_weights is not None:
        weights = np.array([class_weights[int(g)] for g in labels], dtype=np.float32)
        ds = tf.data.Dataset.zip((ds, tf.data.Dataset.from_tensor_slices(weights)))
        ds = ds.map(lambda pair, w: (pair[0], pair[1], w))
    if cache:
        ds = ds.cache()                              # decoded images stay in RAM
    if training:
        ds = ds.shuffle(config.SHUFFLE_BUFFER, seed=config.SEED, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def get_split_datasets(head: str = "softmax", use_ben_graham: bool = None,
                       use_class_weights: bool = None) -> dict:
    """One call for training scripts: APTOS train/val/test datasets plus class weights.

    Returns a dict with ``train``, ``val``, ``test`` datasets, the matching
    DataFrames (``train_df`` ...) and ``class_weights``.
    """
    if use_class_weights is None:
        use_class_weights = config.USE_CLASS_WEIGHTS
    train, val, test = (add_processed_paths(p, "aptos", use_ben_graham)
                        for p in make_splits(load_metadata("aptos")))
    weights = compute_class_weights(train["diagnosis"]) if use_class_weights else None
    return {
        "train": make_dataset(train["processed_path"], train["diagnosis"], training=True,
                              head=head, class_weights=weights),
        "val": make_dataset(val["processed_path"], val["diagnosis"], head=head),
        "test": make_dataset(test["processed_path"], test["diagnosis"], head=head),
        "train_df": train, "val_df": val, "test_df": test, "class_weights": weights,
    }


# --------------------------------------------------------------------------
# Sample images kept in the repo
# --------------------------------------------------------------------------
def save_sample_images(idrid_test: pd.DataFrame, per_grade: int = config.SAMPLE_PER_GRADE,
                       max_side: int = 1024) -> pd.DataFrame:
    """Copy a few IDRiD test photos per grade into ``data/sample/`` (+ labels.csv).

    The samples come from IDRiD only: its authors release it under CC BY 4.0,
    which allows sharing, while APTOS images are not redistributed in the
    public repository. Photos are shrunk to at most ``max_side`` pixels and
    saved as JPEG so the folder stays small, while still being "raw" photos
    the app can preprocess like any upload.
    """
    config.SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for old in config.SAMPLE_DIR.glob("*.jpg"):         # drop samples from earlier runs
        old.unlink()
    chosen = pd.concat([group.sample(min(per_grade, len(group)), random_state=config.SEED)
                        for _, group in idrid_test.groupby("diagnosis")])     # keeps every column

    rows = []
    for row in chosen.itertuples(index=False):
        image = cv2.imread(str(row.path))
        scale = max_side / max(image.shape[:2])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        name = f"idrid_{row.id_code}.jpg"
        cv2.imwrite(str(config.SAMPLE_DIR / name), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append({"file": name, "source": "idrid", "id_code": row.id_code,
                     "diagnosis": int(row.diagnosis),
                     "grade_name": config.GRADE_NAMES[int(row.diagnosis)]})
    labels = pd.DataFrame(rows)
    labels.to_csv(config.SAMPLE_DIR / "labels.csv", index=False)
    return labels


def main() -> None:
    """Build (or load) the split, print a summary and refresh ``data/sample/``."""
    import argparse

    parser = argparse.ArgumentParser(description="Create the train/val/test split.")
    parser.add_argument("--rebuild", action="store_true", help="re-create the saved split")
    args = parser.parse_args()

    train, val, test = make_splits(load_metadata("aptos"), rebuild=args.rebuild)
    print(split_summary(train, val, test).to_string())
    print("Class weights (train):", compute_class_weights(train["diagnosis"]))

    if config.DEBUG:
        return
    try:
        _, _, idrid_test = make_splits(load_metadata("idrid"), dataset="idrid")
    except Exception as error:                      # IDRiD is only needed for the sample folder
        print("IDRiD not available, sample folder not refreshed:", error)
        return
    labels = save_sample_images(idrid_test)
    print(f"Saved {len(labels)} IDRiD sample images to {config.SAMPLE_DIR}")


if __name__ == "__main__":
    main()
