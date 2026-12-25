"""MC Dropout uncertainty, abstention threshold and the risk-coverage curve (E5).

Spec section 9.2: the grading model is run T = 20 times on the same image with
dropout switched on (``MCDropout.mc_active``); each pass drops different
neurons. The mean of the 20 softmax vectors is the prediction and its
predictive entropy is the uncertainty. Above an entropy threshold chosen on
the *validation* split (the value that keeps 85% of images), the system says
"Uncertain: refer to specialist" instead of giving a grade.

Speed-up without changing the result: the only dropout layer is in the head,
after the backbone and the pooling, so the backbone part is run once per
image and only the head (MC Dropout + output layer) is repeated 20 times.
This gives exactly the same distribution of outputs as 20 full passes.

Outputs:

* ``reports/uncertainty_thresholds.json``   entropy cut-offs used by the app
* ``reports/uncertainty_results.json``      E5 table and the headline sentence
* ``reports/evaluation/risk_coverage.csv``  QWK / accuracy at every coverage
* ``reports/figures/risk_coverage.png``     the risk-coverage curve

Run:  python -m src.uncertainty
"""

import json

import numpy as np
import pandas as pd

import config

TABLE_COVERAGES = (1.0, 0.9, 0.8, 0.7)                   # rows of the E5 table in the report
CURVE_COVERAGES = np.round(np.arange(0.5, 1.0001, 0.05), 2)
AMBER_KEEP_FRACTION = 0.5     # below the median validation entropy the badge is green
RANDOM_ORDERINGS = 200        # baseline: refer the same number of images at random


def thresholds_path():
    """Where the entropy thresholds for the app are stored."""
    return config.REPORTS_DIR / "uncertainty_thresholds.json"


def results_path():
    """Where the E5 results are stored."""
    return config.REPORTS_DIR / "uncertainty_results.json"


# --------------------------------------------------------------------------
# MC Dropout
# --------------------------------------------------------------------------
def split_at_mc_dropout(model) -> tuple:
    """Split a model into (deterministic part, head layers from the MCDropout layer onwards).

    The augmentation block is left out because it does nothing at prediction time.
    """
    import keras

    from src.models import INPUT_SHAPE, MCDropout

    layers = [layer for layer in model.layers if layer.name != "augmentation"]
    index = next(i for i, layer in enumerate(layers) if isinstance(layer, MCDropout))
    feature_model = keras.Sequential([keras.Input(shape=INPUT_SHAPE), *layers[:index]],
                                     name=f"{model.name}_features")
    return feature_model, layers[index:]


def mc_predict(model, data, passes: int = config.MC_PASSES) -> np.ndarray:
    """Run ``passes`` predictions with MC Dropout on; returns shape (passes, n_images, outputs).

    Args:
        model: a trained model containing an ``MCDropout`` layer.
        data: an array of 224x224x3 images (0-255) or a ``tf.data`` dataset of them.
    """
    import tensorflow as tf

    from src.models import set_mc_dropout

    feature_model, head = split_at_mc_dropout(model)
    features = feature_model.predict(data, batch_size=config.BATCH_SIZE, verbose=0)
    set_mc_dropout(model, True)
    try:
        outputs = []
        for _ in range(passes):
            x = tf.convert_to_tensor(features)
            for layer in head:
                x = layer(x)                    # MCDropout drops units because mc_active is on
            outputs.append(np.asarray(x))
    finally:
        set_mc_dropout(model, False)            # ordinary predictions stay deterministic
    return np.stack(outputs)


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    """Entropy of the mean probabilities (natural log): 0 = certain, ln 5 = 1.61 = no idea."""
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return -(probs * np.log(probs)).sum(axis=-1)


def summarise_passes(passes: np.ndarray) -> dict:
    """Mean probabilities, predicted grade, entropy and spread of the top class over the passes."""
    mean = passes.mean(axis=0)
    grade = mean.argmax(axis=-1)
    top_std = np.take_along_axis(passes.std(axis=0), grade[..., None], axis=-1)[..., 0]
    return {"mean": mean, "grade": grade, "entropy": predictive_entropy(mean), "top_std": top_std}


def choose_threshold(val_entropy, keep: float = config.UNCERTAINTY_KEEP_FRACTION) -> float:
    """Entropy value below which ``keep`` of the validation images fall."""
    return float(np.quantile(np.asarray(val_entropy), keep))


def badge(entropy: float, thresholds: dict) -> str:
    """Traffic-light badge for the app: green, amber, or red (= refer to specialist)."""
    if entropy > thresholds["refer_above"]:
        return "red"
    if entropy > thresholds["amber_above"]:
        return "amber"
    return "green"


# --------------------------------------------------------------------------
# Risk-coverage
# --------------------------------------------------------------------------
def risk_coverage(y_true, y_pred, entropy, coverages=CURVE_COVERAGES) -> pd.DataFrame:
    """QWK and accuracy on the images kept when the most uncertain ones are referred.

    For coverage c, the ``c`` share of images with the lowest entropy is kept.
    The ``random_qwk`` column is the baseline of referring the same number of
    images at random (mean over many random orderings).
    """
    from sklearn.metrics import accuracy_score

    from src.thresholds import qwk

    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    order = np.argsort(entropy, kind="stable")              # most certain first
    rng = np.random.default_rng(config.SEED)
    random_orders = [rng.permutation(len(y_true)) for _ in range(RANDOM_ORDERINGS)]
    rows = []
    for coverage in coverages:
        k = max(int(round(coverage * len(y_true))), 2)
        kept = order[:k]
        ref_true = y_true[kept] >= config.REFERABLE_FROM_GRADE
        ref_pred = y_pred[kept] >= config.REFERABLE_FROM_GRADE
        rows.append({
            "coverage": float(coverage), "images_kept": k,
            "qwk": round(qwk(y_true[kept], y_pred[kept]), 4),
            "accuracy": round(float(accuracy_score(y_true[kept], y_pred[kept])), 4),
            "referable_sensitivity": round(float((ref_pred & ref_true).sum() / max(ref_true.sum(), 1)), 4),
            "random_qwk": round(float(np.mean([qwk(y_true[o[:k]], y_pred[o[:k]]) for o in random_orders])), 4),
        })
    return pd.DataFrame(rows)


def plot_risk_coverage(curve: pd.DataFrame, label: str):
    """QWK against coverage: entropy-based referral versus referring at random."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(curve["coverage"] * 100, curve["qwk"], color="#257de0", linewidth=2, marker="o",
            markersize=4, label="refer the most uncertain (MC Dropout entropy)")
    ax.plot(curve["coverage"] * 100, curve["random_qwk"], color="#8c8c8c", linewidth=2, linestyle="--",
            label="refer at random (baseline)")
    ax.invert_xaxis()                       # left = no abstention, right = more images referred
    ax.set_xlabel("Images graded by the model (coverage, %)")
    ax.set_ylabel("QWK on the graded images")
    ax.set_title(f"Risk-coverage, {label}, APTOS test set", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    path = config.FIGURES_DIR / "risk_coverage.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Thresholds for every model offered in the app
# --------------------------------------------------------------------------
def _split_data(split: str, use_ben_graham: bool = True) -> tuple:
    """``(DataFrame, dataset)`` for the APTOS validation or test split."""
    from src import data

    train, val, test = data.make_splits(data.load_metadata("aptos"))
    df = data.add_processed_paths({"val": val, "test": test}[split], "aptos", use_ben_graham)
    return df, data.make_dataset(df["processed_path"], df["diagnosis"])


def _tflite_val_entropy(val_df: pd.DataFrame) -> np.ndarray:
    """Entropy of the TFLite model's single softmax on the validation split (no dropout in TFLite)."""
    import os

    import cv2

    from src.export_tflite import TFLITE_PATH, TFLiteGrader

    grader = TFLiteGrader(TFLITE_PATH, threads=os.cpu_count() or 1)
    images = np.stack([cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in val_df["processed_path"]])
    return predictive_entropy(grader.predict(images.astype("float32")))


def fit_app_thresholds() -> dict:
    """Entropy cut-offs (red = keep 85% of validation, amber = keep 50%) for each app model."""
    from src.evaluate import ENSEMBLE, load_trained_model

    val_df, val_ds = _split_data("val")
    entropies = {}
    for run in ("efficientnet", "mobilenet"):
        entropies[run] = summarise_passes(mc_predict(load_trained_model(run), val_ds))["entropy"]
    ensemble_passes = np.mean([mc_predict(load_trained_model(r), val_ds) for r in ENSEMBLE], axis=0)
    entropies["ensemble"] = summarise_passes(ensemble_passes)["entropy"]
    entropies["tflite"] = _tflite_val_entropy(val_df)
    thresholds = {name: {"refer_above": round(choose_threshold(e), 4),
                         "amber_above": round(choose_threshold(e, AMBER_KEEP_FRACTION), 4),
                         "fitted_on": f"APTOS validation split ({len(e)} images)",
                         "mc_passes": 1 if name == "tflite" else config.MC_PASSES}
                  for name, e in entropies.items()}
    thresholds_path().write_text(json.dumps(thresholds, indent=2))
    return thresholds


def load_app_thresholds() -> dict:
    """Read the entropy cut-offs written by ``python -m src.uncertainty``."""
    path = thresholds_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.uncertainty` first.")
    return json.loads(path.read_text())


# --------------------------------------------------------------------------
# E5
# --------------------------------------------------------------------------
def run_e5(run: str = "efficientnet") -> dict:
    """E5 for one model: threshold on validation, risk-coverage on test, headline sentence."""
    from src.evaluate import RUNS, evaluation_dir, load_trained_model
    from src.thresholds import qwk

    model = load_trained_model(run)
    _, val_ds = _split_data("val")
    test_df, test_ds = _split_data("test")
    val = summarise_passes(mc_predict(model, val_ds))
    test = summarise_passes(mc_predict(model, test_ds))
    y = test_df["diagnosis"].to_numpy()

    threshold = choose_threshold(val["entropy"])
    curve = risk_coverage(y, test["grade"], test["entropy"])
    curve.to_csv(evaluation_dir() / "risk_coverage.csv", index=False)
    table = risk_coverage(y, test["grade"], test["entropy"], TABLE_COVERAGES)

    kept = test["entropy"] <= threshold                  # the validation threshold applied to test
    deterministic = load_trained_model(run).predict(test_ds, verbose=0).argmax(axis=1)
    results = {
        "model": RUNS[run]["label"], "mc_passes": config.MC_PASSES,
        "entropy_threshold": round(threshold, 4),
        "threshold_rule": f"keeps {config.UNCERTAINTY_KEEP_FRACTION:.0%} of the validation split",
        "test_images": int(len(y)),
        "test_referred": int((~kept).sum()),
        "test_referred_share": round(float((~kept).mean()), 4),
        "qwk_all_mc_mean": round(qwk(y, test["grade"]), 4),
        "qwk_all_single_pass": round(qwk(y, deterministic), 4),
        "qwk_kept": round(qwk(y[kept], test["grade"][kept]), 4),
        "mean_entropy_correct": round(float(test["entropy"][test["grade"] == y].mean()), 4),
        "mean_entropy_wrong": round(float(test["entropy"][test["grade"] != y].mean()), 4),
        "table": table.to_dict(orient="records"),
    }
    results["headline"] = (f"By referring the {results['test_referred_share']:.0%} most uncertain test images "
                           f"({results['test_referred']} of {len(y)}) to a specialist, QWK rose from "
                           f"{results['qwk_all_mc_mean']:.3f} to {results['qwk_kept']:.3f}.")
    results_path().write_text(json.dumps(results, indent=2))
    plot_risk_coverage(curve, RUNS[run]["label"])
    return results


def main() -> None:
    """``python -m src.uncertainty``: E5 for M3, then the entropy thresholds for the app."""
    import keras

    keras.utils.set_random_seed(config.SEED)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = run_e5("efficientnet")
    print(pd.DataFrame(results["table"]).to_string(index=False))
    print(results["headline"])
    print(f"Mean entropy: correct {results['mean_entropy_correct']}, wrong {results['mean_entropy_wrong']}")
    print(json.dumps(fit_app_thresholds(), indent=2))
    print(f"Saved {results_path()}, {thresholds_path()} and the risk-coverage figure")


if __name__ == "__main__":
    main()
