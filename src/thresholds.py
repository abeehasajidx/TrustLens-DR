"""QWK threshold tuning for the regression head (M3-R).

M3-R predicts one number per image, such as 2.3. Four cut-offs turn that number
into a grade: below the 1st cut-off is grade 0, between the 1st and 2nd is
grade 1, and so on. They start at [0.5, 1.5, 2.5, 3.5] (plain rounding) and are
tuned on the **validation** split to maximise quadratic weighted kappa (QWK).
The test split is never used here, so the tuned cut-offs cannot leak test
information into the results.

Usage (after training M3-R)::

    python -m src.thresholds --run efficientnet_regression
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

import config

DEFAULT_THRESHOLDS = [0.5, 1.5, 2.5, 3.5]
SEARCH_STEP = 0.01      # candidate cut-offs are tried every 0.01 grade
MAX_PASSES = 10         # coordinate-search passes over the four cut-offs


def qwk(y_true, y_pred) -> float:
    """Quadratic weighted kappa between two lists of integer grades."""
    return float(cohen_kappa_score(np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int),
                                   weights="quadratic"))


def apply_thresholds(scores, thresholds=DEFAULT_THRESHOLDS) -> np.ndarray:
    """Turn regression outputs into grades 0-4 using sorted cut-offs.

    ``np.digitize`` counts how many cut-offs each score is above, which is
    exactly the grade (scores below the first cut-off -> 0, above the last -> 4).
    """
    scores = np.asarray(scores, dtype=float).reshape(-1)
    return np.digitize(scores, np.sort(np.asarray(thresholds, dtype=float))).astype(int)


def tune_thresholds(scores, labels, initial=DEFAULT_THRESHOLDS,
                    step: float = SEARCH_STEP, max_passes: int = MAX_PASSES) -> tuple:
    """Find the four cut-offs that maximise QWK on the given (validation) data.

    Coordinate search: move one cut-off at a time to the value that gives the
    best QWK, keeping it between its neighbours so the cut-offs stay in order,
    and repeat until a full pass changes nothing. It is deterministic, needs
    no extra library and is easy to explain, unlike a random optimiser.

    Returns:
        ``(thresholds, qwk_before, qwk_after)`` where ``qwk_before`` uses the
        starting cut-offs.
    """
    scores = np.asarray(scores, dtype=float).reshape(-1)
    labels = np.asarray(labels, dtype=int).reshape(-1)
    cuts = list(map(float, initial))
    before = best = qwk(labels, apply_thresholds(scores, cuts))
    low_end = min(scores.min(), cuts[0]) - step          # search range covers all scores
    high_end = max(scores.max(), cuts[-1]) + step

    for _ in range(max_passes):
        improved = False
        for i in range(len(cuts)):
            low = cuts[i - 1] + step if i > 0 else low_end
            high = cuts[i + 1] - step if i < len(cuts) - 1 else high_end
            for candidate in np.arange(low, high + step / 2, step):
                trial = cuts.copy()
                trial[i] = float(candidate)
                score = qwk(labels, apply_thresholds(scores, trial))
                if score > best + 1e-12:                 # only strict gains move a cut-off
                    best, cuts, improved = score, trial, True
        if not improved:
            break
    return [round(c, 4) for c in cuts], before, best


def thresholds_path(run_name: str) -> Path:
    """Where the tuned cut-offs of one regression run are stored."""
    return config.REPORTS_DIR / f"thresholds_{run_name}.json"


def save_thresholds(thresholds, run_name: str, qwk_before: float, qwk_after: float) -> Path:
    """Write the cut-offs and the validation QWK before/after tuning to JSON."""
    path = thresholds_path(run_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "run": run_name, "thresholds": list(thresholds),
        "start_thresholds": DEFAULT_THRESHOLDS, "tuned_on": "validation split",
        "val_qwk_before": round(qwk_before, 4), "val_qwk_after": round(qwk_after, 4),
    }, indent=2))
    return path


def load_thresholds(run_name: str) -> list:
    """Read the tuned cut-offs of a regression run (falls back to plain rounding)."""
    path = thresholds_path(run_name)
    if not path.exists():
        print(f"Warning: {path} not found, using the default cut-offs {DEFAULT_THRESHOLDS}")
        return list(DEFAULT_THRESHOLDS)
    return json.loads(path.read_text())["thresholds"]


def main() -> None:
    """Re-tune the cut-offs of a trained regression model on the validation split."""
    parser = argparse.ArgumentParser(description="Tune M3-R cut-offs on the validation split.")
    parser.add_argument("--run", default="efficientnet_regression",
                        help="run name; weights are read from models/<run>.weights.h5")
    args = parser.parse_args()

    from src import data, models

    model = models.build_efficientnet(head="regression", weights=None)
    model.load_weights(config.MODELS_DIR / f"{args.run}.weights.h5")
    splits = data.get_split_datasets(head="regression", use_class_weights=False)
    scores = model.predict(splits["val"], verbose=0).reshape(-1)
    cuts, before, after = tune_thresholds(scores, splits["val_df"]["diagnosis"])
    path = save_thresholds(cuts, args.run, before, after)
    print(f"Cut-offs {cuts}: validation QWK {before:.4f} -> {after:.4f} (saved to {path})")


if __name__ == "__main__":
    main()
