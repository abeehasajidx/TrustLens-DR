"""Image quality gate: reject photos the model should not grade.

Four checks run on the raw photo before the model sees it:

=================  ==========================================  ==============================
Check              How                                         Rejection rule
=================  ==========================================  ==============================
Blur               variance of the Laplacian inside the retina below 2nd percentile (train)
Too dark           mean brightness inside the retina           below 2nd percentile (train)
Over-exposed       share of retina pixels above grey level 250 above 98th percentile (train)
No retina found    share of non-black pixels in the photo      under 30% of the image
=================  ==========================================  ==============================

The percentile thresholds are fitted on the APTOS *training* split only and
saved to ``reports/quality_thresholds.json``, so they are justified by data
rather than guessed. Metrics are measured after cropping and resizing to a
fixed 512 px, so photos from cameras with different resolutions are comparable.

Run:  python -m src.quality      (fits thresholds, reports rejection rates)
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config
from src.preprocess import circle_mask, crop_black_border, pad_to_square, read_rgb, resize


@dataclass
class QualityResult:
    """Outcome of the quality gate for one photo."""
    ok: bool
    reason: str = ""                       # empty when ok
    metrics: dict = field(default_factory=dict)

    @property
    def message(self) -> str:
        """Text shown to the user: ``OK`` or ``RETAKE PHOTO: <reason>``."""
        return "OK" if self.ok else f"RETAKE PHOTO: {self.reason}"


def compute_quality_metrics(image: np.ndarray) -> dict:
    """Measure blur, brightness, over-exposure and retina area of one RGB photo.

    Returns a dict with ``blur`` (Laplacian variance, higher = sharper),
    ``brightness`` (0-255), ``overexposed`` (0-1) and ``retina_fraction`` (0-1).
    """
    grey_full = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    retina_fraction = float((grey_full > config.CROP_THRESHOLD).mean())

    size = config.QUALITY_WORK_SIZE
    work = resize(pad_to_square(crop_black_border(image)), size)
    grey = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    # Shrink the circle a little: the sharp retina edge would otherwise dominate the blur score
    inside = circle_mask(size, shrink=size // 40).astype(bool)
    retina_pixels = grey[inside]

    laplacian = cv2.Laplacian(grey, cv2.CV_64F)
    return {
        "blur": float(laplacian[inside].var()),
        "brightness": float(retina_pixels.mean()),
        "overexposed": float((retina_pixels > config.QUALITY_OVEREXPOSED_LEVEL).mean()),
        "retina_fraction": retina_fraction,
    }


def fit_thresholds(train_meta: pd.DataFrame) -> dict:
    """Derive the rejection thresholds from the training images' quality metrics."""
    readable = train_meta[train_meta["readable"]]
    return {
        "blur_min": float(np.percentile(readable["blur"], config.QUALITY_BLUR_PERCENTILE)),
        "brightness_min": float(np.percentile(readable["brightness"], config.QUALITY_DARK_PERCENTILE)),
        "overexposed_max": float(np.percentile(readable["overexposed"],
                                               config.QUALITY_OVEREXPOSED_PERCENTILE)),
        "retina_fraction_min": config.QUALITY_MIN_RETINA_FRACTION,
        "fitted_on_images": int(len(readable)),
        "percentiles": {"blur": config.QUALITY_BLUR_PERCENTILE,
                        "brightness": config.QUALITY_DARK_PERCENTILE,
                        "overexposed": config.QUALITY_OVEREXPOSED_PERCENTILE},
    }


def save_thresholds(thresholds: dict, path: Path = config.QUALITY_THRESHOLDS_JSON) -> None:
    """Write thresholds to JSON (small file, committed so the app works from a fresh clone)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(thresholds, indent=2))


def load_thresholds(path: Path = config.QUALITY_THRESHOLDS_JSON) -> dict:
    """Read the fitted thresholds; tells the user how to create them if missing."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.quality` first.")
    return json.loads(Path(path).read_text())


def judge(metrics: dict, thresholds: dict) -> QualityResult:
    """Apply the four rules to already-measured metrics (first failing rule wins)."""
    t = thresholds
    if metrics["retina_fraction"] < t["retina_fraction_min"]:
        reason = f"no retina found (retina covers {metrics['retina_fraction']:.0%} of the photo)"
    elif metrics["brightness"] < t["brightness_min"]:
        reason = f"photo too dark (brightness {metrics['brightness']:.1f} < {t['brightness_min']:.1f})"
    elif metrics["overexposed"] > t["overexposed_max"]:
        reason = (f"photo over-exposed ({metrics['overexposed']:.1%} saturated pixels "
                  f"> {t['overexposed_max']:.1%})")
    elif metrics["blur"] < t["blur_min"]:
        reason = f"photo blurry (sharpness {metrics['blur']:.1f} < {t['blur_min']:.1f})"
    else:
        return QualityResult(ok=True, metrics=metrics)
    return QualityResult(ok=False, reason=reason, metrics=metrics)


def check_quality(source, thresholds: dict = None) -> QualityResult:
    """Run the quality gate on one photo (file path or RGB uint8 array).

    Example:
        >>> result = check_quality("data/sample/aptos_000c1434d8d7.jpg")
        >>> result.message
        'OK'
    """
    if thresholds is None:
        thresholds = load_thresholds()
    try:
        image = read_rgb(source) if isinstance(source, (str, Path)) else np.asarray(source, dtype=np.uint8)
    except ValueError:
        return QualityResult(ok=False, reason="file could not be read")
    return judge(compute_quality_metrics(image), thresholds)


def rejection_report(meta: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Return, per image, whether the gate rejects it and why (used for EDA and the report)."""
    rows = []
    for row in meta[meta["readable"]].itertuples(index=False):
        metrics = {k: getattr(row, k) for k in ("blur", "brightness", "overexposed", "retina_fraction")}
        result = judge(metrics, thresholds)
        rows.append({"id_code": row.id_code, "rejected": not result.ok,
                     "reason": result.reason.split(" (")[0]})
    return pd.DataFrame(rows)


def main() -> None:
    """Fit thresholds on the training split and print rejection rates per split."""
    from src.data import load_metadata, load_processed_meta, make_splits

    train, val, test = make_splits(load_metadata("aptos"))
    meta = load_processed_meta("aptos")
    thresholds = fit_thresholds(meta[meta["id_code"].isin(train["id_code"])])
    save_thresholds(thresholds)
    print("Quality thresholds (fitted on the training split):")
    print(json.dumps(thresholds, indent=2))

    for name, part in (("train", train), ("val", val), ("test", test)):
        report = rejection_report(meta[meta["id_code"].isin(part["id_code"])], thresholds)
        print(f"{name:5s}: {report['rejected'].mean():.1%} rejected  "
              f"{report.loc[report['rejected'], 'reason'].value_counts().to_dict()}")

    from src.eda import plot_rejected_examples      # figure of what the gate rejects
    plot_rejected_examples(load_metadata("aptos"), meta, thresholds)


if __name__ == "__main__":
    main()
