"""Exploratory data analysis and data-quality checks (figures go to reports/figures/).

The six checks from the specification, plus two figures for the report:

1. ``class_balance.png``        images per grade (recounted from the data)
2. corrupt-file count            printed and stored in ``reports/eda_summary.json``
3. ``image_sizes.png``          histogram of original widths and heights
4. ``quality_metrics.png``      brightness, blur, over-exposure and retina-area
                                 histograms with the quality-gate thresholds
5. ``sample_grid_*.png``        5x5 grid, one row per grade (raw and processed)
6. ``duplicates.png``           photos that appear more than once (by image hash)
+  ``split_distribution.png``   grades per train/val/test part (stratification check)
+  ``preprocessing_steps.png``  one photo through every preprocessing step

Run:  python -m src.eda        (after python -m src.preprocess)
"""

import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")                     # write files only; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src import preprocess
from src.data import (add_processed_paths, find_duplicates, load_metadata, load_processed_meta,
                      make_splits, split_summary)

# Chart colours: one hue for single-series charts, three fixed hues for train/val/test.
SERIES_BLUE = "#257de0"
SPLIT_COLOURS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
TEXT_INK = "#191919"
MUTED_INK = "#666666"
GRID_INK = "#e6e6e6"


def _style() -> None:
    """Shared, quiet chart style: light grid, no top/right spines, readable fonts."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": MUTED_INK, "axes.labelcolor": TEXT_INK,
        "xtick.color": MUTED_INK, "ytick.color": MUTED_INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID_INK, "grid.linewidth": 0.8,
        "axes.axisbelow": True,
    })


def _save(fig, name: str) -> None:
    """Save a figure into reports/figures/ and close it."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print("Saved", path.relative_to(config.ROOT_DIR))


# --------------------------------------------------------------------------
# 1. Class balance
# --------------------------------------------------------------------------
def plot_class_balance(df: pd.DataFrame) -> pd.DataFrame:
    """Bar chart of images per grade; returns the count/share table."""
    counts = df["diagnosis"].value_counts().reindex(range(config.NUM_CLASSES), fill_value=0)
    table = pd.DataFrame({"grade": counts.index,
                          "name": [config.GRADE_NAMES[g] for g in counts.index],
                          "images": counts.values,
                          "share": (counts.values / counts.sum()).round(4)})
    table.to_csv(config.REPORTS_DIR / "class_balance.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    labels = [f"{g}\n{n}" for g, n in zip(table["grade"], table["name"])]
    bars = ax.bar(labels, table["images"], color=SERIES_BLUE, width=0.6)
    for bar, n, share in zip(bars, table["images"], table["share"]):
        ax.annotate(f"{n:,}  ({share:.0%})", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", color=TEXT_INK)
    ax.set_ylabel("Images")
    ax.set_title(f"APTOS 2019: images per grade (n = {len(df):,})")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, table["images"].max() * 1.15)
    _save(fig, "class_balance.png")
    return table


def plot_split_distribution(train, val, test) -> None:
    """Grouped bars: share of each grade in train / val / test (should match)."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    width = 0.26
    x = np.arange(config.NUM_CLASSES)
    for k, (name, part) in enumerate((("train", train), ("val", val), ("test", test))):
        share = part["diagnosis"].value_counts(normalize=True).reindex(x, fill_value=0)
        ax.bar(x + (k - 1) * (width + 0.02), share.values, width,
               color=SPLIT_COLOURS[name], label=f"{name} (n = {len(part):,})")
    ax.set_xticks(x, [f"{g}\n{config.GRADE_NAMES[g]}" for g in x], fontsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Share of images in the part")
    ax.set_title("Stratified 70/15/15 split keeps each grade's share")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False)
    _save(fig, "split_distribution.png")


# --------------------------------------------------------------------------
# 3 + 4. Image sizes and quality metrics
# --------------------------------------------------------------------------
def plot_image_sizes(meta: pd.DataFrame) -> None:
    """Histograms of the original photo widths and heights."""
    readable = meta[meta["readable"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, column in zip(axes, ("width", "height")):
        ax.hist(readable[column], bins=40, color=SERIES_BLUE, edgecolor="white", linewidth=0.5)
        ax.set_xlabel(f"{column.capitalize()} (pixels)")
        ax.set_ylabel("Images")
        ax.set_title(f"Original {column}: {int(readable[column].min())}-{int(readable[column].max())} px")
    _save(fig, "image_sizes.png")


def plot_quality_metrics(meta: pd.DataFrame, thresholds: dict = None) -> None:
    """Histograms of the four quality-gate metrics, with rejection thresholds if fitted."""
    readable = meta[meta["readable"]]
    panels = [("brightness", "Mean brightness inside retina (0-255)", "brightness_min", False),
              ("blur", "Sharpness: Laplacian variance (log scale)", "blur_min", True),
              ("overexposed", "Share of saturated pixels (> 250)", "overexposed_max", False),
              ("retina_fraction", "Share of photo covered by retina", "retina_fraction_min", False)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    for ax, (column, title, key, log) in zip(axes.flat, panels):
        values = readable[column].clip(lower=1e-3) if log else readable[column]
        bins = np.logspace(np.log10(values.min()), np.log10(values.max()), 40) if log else 40
        ax.hist(values, bins=bins, color=SERIES_BLUE, edgecolor="white", linewidth=0.5)
        if log:
            ax.set_xscale("log")
        if thresholds and key in thresholds:
            limit = thresholds[key]
            ax.axvline(limit, color=TEXT_INK, linestyle="--", linewidth=1.5)
            ax.annotate(f"reject {'below' if key.endswith('min') else 'above'} {limit:.3g}",
                        (limit, ax.get_ylim()[1] * 0.92), xytext=(4, 0),
                        textcoords="offset points", color=TEXT_INK, fontsize=9)
        ax.set_title(title)
        ax.set_ylabel("Images")
    fig.suptitle("Photo quality across APTOS (dashed line = quality-gate threshold)",
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    _save(fig, "quality_metrics.png")


# --------------------------------------------------------------------------
# 5. Sample grids
# --------------------------------------------------------------------------
def _thumbnail(path, size: int = 224) -> np.ndarray:
    """Load an image as RGB and shrink it for a grid cell (keeps the aspect ratio)."""
    image = preprocess.read_rgb(path)
    scale = size / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def plot_sample_grid(df: pd.DataFrame, column: str, name: str, title: str, per_grade: int = 5) -> None:
    """5x5 grid of photos, one row per grade, read from ``df[column]``."""
    fig, axes = plt.subplots(config.NUM_CLASSES, per_grade,
                             figsize=(per_grade * 1.9, config.NUM_CLASSES * 1.9))
    for grade in range(config.NUM_CLASSES):
        rows = df[df["diagnosis"] == grade]
        picks = rows.sample(min(per_grade, len(rows)), random_state=config.SEED)
        for k in range(per_grade):
            ax = axes[grade, k]
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if k < len(picks):
                ax.imshow(_thumbnail(picks.iloc[k][column]))
            if k == 0:
                ax.set_ylabel(f"{grade}: {config.GRADE_NAMES[grade]}", fontsize=9, color=TEXT_INK)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    _save(fig, name)


def plot_preprocessing_steps(path) -> None:
    """One photo shown after every preprocessing step (figure for the methodology section)."""
    steps = preprocess.preprocessing_steps(path)
    fig, axes = plt.subplots(1, len(steps), figsize=(3 * len(steps), 3.2))
    for ax, (label, image) in zip(axes, steps.items()):
        ax.imshow(image)
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    _save(fig, "preprocessing_steps.png")


# --------------------------------------------------------------------------
# 6. Duplicates
# --------------------------------------------------------------------------
def plot_duplicates(df: pd.DataFrame, meta: pd.DataFrame, max_groups: int = 4) -> pd.DataFrame:
    """Save the duplicate list to CSV and show a few duplicate pairs side by side."""
    dups = find_duplicates(meta)
    dups.to_csv(config.REPORTS_DIR / "duplicates.csv", index=False)
    if dups.empty:
        print("No duplicate photos found.")
        return dups

    paths = df.set_index("id_code")["path"]
    groups = list(dups.groupby("dhash"))[:max_groups]
    fig, axes = plt.subplots(len(groups), 2, figsize=(5, 2.4 * len(groups)), squeeze=False)
    for row, (_, group) in enumerate(groups):
        for col in range(2):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(group):
                item = group.iloc[col]
                ax.imshow(_thumbnail(paths[item["id_code"]], 160))
                ax.set_title(f"{item['id_code'][:12]}  grade {item['diagnosis']}", fontsize=8)
    n_conflict = dups.loc[~dups["labels_agree"], "dhash"].nunique()
    fig.suptitle(f"{dups['dhash'].nunique()} duplicate groups "
                 f"({n_conflict} with conflicting grades)", fontweight="bold")
    fig.tight_layout()
    _save(fig, "duplicates.png")
    return dups


def plot_rejected_examples(df: pd.DataFrame, meta: pd.DataFrame, thresholds: dict, n: int = 8) -> None:
    """Show the photos the quality gate rejects, with the reason (one per cell)."""
    from src.quality import rejection_report

    _style()
    report = rejection_report(meta, thresholds)
    rejected = report[report["rejected"]].head(n)
    if rejected.empty:
        print("Quality gate rejects no images.")
        return
    paths = df.set_index("id_code")["path"]
    cols = 4
    rows = int(np.ceil(len(rejected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, item in zip(axes.flat, rejected.itertuples(index=False)):
        ax.imshow(_thumbnail(paths[item.id_code], 200))
        ax.set_title(item.reason, fontsize=8)
    fig.suptitle("Photos the quality gate sends back (\"Retake photo\")", fontweight="bold")
    fig.tight_layout()
    _save(fig, "quality_rejected_examples.png")


# --------------------------------------------------------------------------
# Run everything
# --------------------------------------------------------------------------
def run_eda() -> dict:
    """Produce every EDA figure and a JSON summary of the data checks."""
    _style()
    config.ensure_dirs()
    df = load_metadata("aptos")
    meta = load_processed_meta("aptos")
    train, val, test = make_splits(df)

    try:
        from src.quality import load_thresholds
        thresholds = load_thresholds()
    except FileNotFoundError:
        thresholds = None                       # run src.quality later to draw the lines

    balance = plot_class_balance(df)
    plot_split_distribution(train, val, test)
    plot_image_sizes(meta)
    plot_quality_metrics(meta, thresholds)
    plot_sample_grid(df, "path", "sample_grid_raw.png", "Raw APTOS photos, one row per grade")
    processed = add_processed_paths(df, "aptos")
    processed = processed[processed["processed_path"].map(os.path.exists)]
    if not processed.empty:
        plot_sample_grid(processed, "processed_path", "sample_grid_processed.png",
                         "After preprocessing (crop, mask, Ben Graham)")
    plot_preprocessing_steps(df[df["diagnosis"] == 4].iloc[0]["path"])
    dups = plot_duplicates(df, meta)

    readable = meta[meta["readable"]]
    summary = {
        "images": int(len(df)),
        "unreadable_files": int((~meta["readable"]).sum()),
        "class_balance": balance.set_index("grade")["images"].to_dict(),
        "majority_class_accuracy": float(balance["share"].max()),
        "width_range": [int(readable["width"].min()), int(readable["width"].max())],
        "height_range": [int(readable["height"].min()), int(readable["height"].max())],
        "duplicate_groups": int(dups["dhash"].nunique()) if not dups.empty else 0,
        "duplicate_images": int(len(dups)),
        "duplicate_groups_with_conflicting_grades":
            int(dups.loc[~dups["labels_agree"], "dhash"].nunique()) if not dups.empty else 0,
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
    }
    config.EDA_SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(split_summary(train, val, test).to_string())
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_eda()
