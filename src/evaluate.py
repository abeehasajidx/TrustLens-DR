"""Evaluation of every trained model on the held-out test sets (E1-E4) and error analysis.

All numbers in the report's results tables come from here. Every model is
scored on the same 453-image APTOS test split; M3 is also scored on the
103-image IDRiD test set (E4) to measure the cost of a new camera and clinic.

Metrics (spec section 8):

* QWK (main): grades are ordered, so a 0 -> 4 mistake costs more than 1 -> 2
* accuracy, macro-F1 (gives the rare grades 1 and 3 equal weight)
* per-grade precision / recall
* referable DR (grade >= 2): sensitivity, specificity and ROC-AUC on P(grade >= 2)
* weights size (MB) and milliseconds per image on the Mac CPU (batch of 1)

Outputs:

* ``reports/evaluation/test_metrics.csv``       one row per model and test set
* ``reports/evaluation/per_grade_<run>.csv``    precision / recall / F1 per grade
* ``reports/evaluation/predictions_<run>_<set>.csv``  every test prediction
* ``reports/figures/confusion_matrices.png``    M1 and M3 side by side
* ``reports/figures/roc_referable.png``         referable-DR ROC for M1-M4
* ``reports/evaluation/failure_cases.csv`` + ``reports/figures/failure_cases.png``
* ``reports/figures/gradcam_grid.png``          2 correct M3 predictions per grade

Run:  python -m src.evaluate --all
"""

import argparse
import json
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import config

# Every trained run: what it is, how to rebuild it and which images it expects
RUNS = {
    "baseline": {"label": "M1 Baseline CNN", "model": "baseline", "head": "softmax", "ben_graham": True},
    "mobilenet": {"label": "M2 MobileNetV2", "model": "mobilenet", "head": "softmax", "ben_graham": True},
    "efficientnet": {"label": "M3 EfficientNetB0", "model": "efficientnet", "head": "softmax",
                     "ben_graham": True},
    "efficientnet_regression": {"label": "M3-R EfficientNetB0 regression", "model": "efficientnet",
                                "head": "regression", "ben_graham": True},
    "efficientnet_nobg_nocw": {"label": "E3-A no Graham, no class weights", "model": "efficientnet",
                               "head": "softmax", "ben_graham": False},
    "efficientnet_nocw": {"label": "E3-B Graham, no class weights", "model": "efficientnet",
                          "head": "softmax", "ben_graham": True},
    "efficientnet_nobg": {"label": "E3-C no Graham, class weights", "model": "efficientnet",
                          "head": "softmax", "ben_graham": False},
    "efficientnet_idrid_ft": {"label": "M3 fine-tuned on IDRiD train", "model": "efficientnet",
                              "head": "softmax", "ben_graham": True},
}
ENSEMBLE = ("mobilenet", "efficientnet")       # M4 = average of the M2 and M3 probabilities
PALETTE = ["#257de0", "#e8833a", "#1aa37a", "#8e5bd0"]   # fixed series order: M1, M2, M3, M4


def evaluation_dir() -> Path:
    """Folder for the evaluation tables (inside ``reports/``)."""
    folder = config.REPORTS_DIR / "evaluation"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# --------------------------------------------------------------------------
# Models and test data
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def load_trained_model(run: str):
    """Rebuild a run's architecture and load its trained weights from ``models/``.

    The model is built with ImageNet weights first on purpose: Keras adds an
    extra input-scaling layer to EfficientNetB0 only in that case, and the
    trained weights expect it. Loaded models are cached, so each loads once.
    """
    from src.models import build_model

    spec = RUNS[run]
    model = build_model(spec["model"], head=spec["head"], weights="imagenet")
    model.load_weights(config.MODELS_DIR / f"{run}.weights.h5")
    return model


def test_data(dataset: str = "aptos", use_ben_graham: bool = True) -> tuple:
    """The test images of one dataset: ``(DataFrame, tf.data.Dataset)`` in a fixed order.

    APTOS: the saved 453-image test split. IDRiD: its official 103-image test set.
    """
    from src import data

    df = data.load_metadata(dataset)
    _, _, test = data.make_splits(df, dataset=dataset)
    test = data.add_processed_paths(test, dataset, use_ben_graham)
    return test, data.make_dataset(test["processed_path"], test["diagnosis"], cache=False)


def grades_from_output(outputs: np.ndarray, run: str) -> np.ndarray:
    """Turn model outputs into grades: argmax of the probabilities, or tuned cut-offs."""
    from src import thresholds as th

    if RUNS.get(run, {}).get("head") == "regression":
        return th.apply_thresholds(outputs, th.load_thresholds(run))
    return np.asarray(outputs).argmax(axis=1)


def referable_score(outputs: np.ndarray) -> np.ndarray:
    """Score for 'referable DR' (grade >= 2): P(grade >= 2), or the regression score itself."""
    outputs = np.asarray(outputs)
    if outputs.ndim == 1 or outputs.shape[1] == 1:
        return outputs.reshape(-1)
    return outputs[:, config.REFERABLE_FROM_GRADE:].sum(axis=1)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, ref_score) -> dict:
    """All headline metrics for one set of predictions.

    Args:
        y_true, y_pred: integer grades 0-4.
        ref_score: higher = more likely referable (used only for the ROC-AUC).
    """
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    from src.thresholds import qwk

    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    ref_true = y_true >= config.REFERABLE_FROM_GRADE
    ref_pred = y_pred >= config.REFERABLE_FROM_GRADE
    # sensitivity = referable eyes caught; specificity = healthy eyes correctly not referred
    sensitivity = (ref_pred & ref_true).sum() / max(ref_true.sum(), 1)
    specificity = (~ref_pred & ~ref_true).sum() / max((~ref_true).sum(), 1)
    auc = roc_auc_score(ref_true, ref_score) if 0 < ref_true.sum() < len(ref_true) else float("nan")
    return {
        "images": int(len(y_true)),
        "qwk": round(qwk(y_true, y_pred), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "referable_sensitivity": round(float(sensitivity), 4),
        "referable_specificity": round(float(specificity), 4),
        "referable_auc": round(float(auc), 4),
    }


def per_grade_table(y_true, y_pred) -> pd.DataFrame:
    """Precision, recall, F1 and support for every grade (``classification_report``)."""
    from sklearn.metrics import precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(config.NUM_CLASSES)),
                                                 zero_division=0)
    return pd.DataFrame({"grade": range(config.NUM_CLASSES), "name": config.GRADE_NAMES,
                         "precision": p.round(4), "recall": r.round(4), "f1": f.round(4), "images": s})


def weights_size_mb(model) -> float:
    """Size of the model's weights file in MB (saved without optimizer state)."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.weights.h5"
        model.save_weights(path)
        return round(path.stat().st_size / 1e6, 2)


def save_predictions(df: pd.DataFrame, outputs: np.ndarray, preds: np.ndarray, name: str) -> Path:
    """Write every test prediction (id, true grade, predicted grade, model output) to CSV."""
    table = pd.DataFrame({"id_code": df["id_code"].values, "true": df["diagnosis"].values, "pred": preds})
    outputs = np.asarray(outputs)
    if outputs.ndim == 2 and outputs.shape[1] == config.NUM_CLASSES:
        for g in range(config.NUM_CLASSES):
            table[f"p{g}"] = outputs[:, g].round(5)
    else:
        table["score"] = outputs.reshape(-1).round(5)
    table["referable_score"] = referable_score(outputs).round(5)
    path = evaluation_dir() / f"predictions_{name}.csv"
    table.to_csv(path, index=False)
    return path


def evaluate_model(run: str, dataset: str = "aptos", timing: bool = True) -> dict:
    """Score one trained run on a test set and save its predictions and per-grade table.

    Returns one row of ``test_metrics.csv``.
    """
    from src.models import count_params
    from src.train import time_per_image

    spec = RUNS[run]
    model = load_trained_model(run)
    df, ds = test_data(dataset, spec["ben_graham"])
    outputs = model.predict(ds, verbose=0)
    preds = grades_from_output(outputs, run)
    save_predictions(df, outputs, preds, f"{run}_{dataset}")
    per_grade_table(df["diagnosis"], preds).to_csv(evaluation_dir() / f"per_grade_{run}_{dataset}.csv",
                                                   index=False)
    row = {"run": run, "label": spec["label"], "test_set": dataset,
           **compute_metrics(df["diagnosis"], preds, referable_score(outputs)),
           "params": count_params(model)["total"], "size_mb": weights_size_mb(model),
           "ms_per_image_mac_cpu": time_per_image(model) if timing else ""}
    print(f"{spec['label']:34s} {dataset:5s} QWK {row['qwk']:.4f}  acc {row['accuracy']:.4f}  "
          f"macro-F1 {row['macro_f1']:.4f}  ref-AUC {row['referable_auc']:.4f}", flush=True)
    return row


def evaluate_ensemble(dataset: str = "aptos") -> dict:
    """M4: average the M2 and M3 probabilities on the test set (no extra training)."""
    from src.models import count_params

    probs, df = [], None
    for run in ENSEMBLE:
        df, ds = test_data(dataset, RUNS[run]["ben_graham"])
        probs.append(load_trained_model(run).predict(ds, verbose=0))
    mean = np.mean(probs, axis=0)
    preds = mean.argmax(axis=1)
    save_predictions(df, mean, preds, f"ensemble_{dataset}")
    per_grade_table(df["diagnosis"], preds).to_csv(evaluation_dir() / f"per_grade_ensemble_{dataset}.csv",
                                                   index=False)
    models_ = [load_trained_model(r) for r in ENSEMBLE]
    row = {"run": "ensemble", "label": "M4 Ensemble (M2 + M3)", "test_set": dataset,
           **compute_metrics(df["diagnosis"], preds, referable_score(mean)),
           "params": sum(count_params(m)["total"] for m in models_),
           "size_mb": round(sum(weights_size_mb(m) for m in models_), 2),
           "ms_per_image_mac_cpu": ""}
    print(f"{row['label']:34s} {dataset:5s} QWK {row['qwk']:.4f}  acc {row['accuracy']:.4f}  "
          f"macro-F1 {row['macro_f1']:.4f}  ref-AUC {row['referable_auc']:.4f}", flush=True)
    return row


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _style_axes(ax) -> None:
    """Recessive axes: no top/right spines, light grid."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)


def plot_confusion_matrices(runs=("baseline", "efficientnet"), dataset: str = "aptos") -> Path:
    """Confusion matrices of two models side by side (rows = true grade, counts in cells)."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 4.6))
    for ax, run in zip(np.atleast_1d(axes), runs):
        table = pd.read_csv(evaluation_dir() / f"predictions_{run}_{dataset}.csv")
        matrix = confusion_matrix(table["true"], table["pred"], labels=list(range(config.NUM_CLASSES)))
        ax.imshow(matrix, cmap="Blues")
        for i in range(config.NUM_CLASSES):
            for j in range(config.NUM_CLASSES):
                dark = matrix[i, j] > matrix.max() / 2
                ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=10,
                        color="white" if dark else "#1a1a1a")
        ax.set_xticks(range(config.NUM_CLASSES))
        ax.set_yticks(range(config.NUM_CLASSES))
        ax.set_xlabel("Predicted grade")
        ax.set_ylabel("True grade")
        from src.thresholds import qwk
        ax.set_title(f"{RUNS[run]['label']}\nQWK {qwk(table['true'], table['pred']):.3f}", fontsize=11)
    fig.tight_layout()
    path = config.FIGURES_DIR / "confusion_matrices.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_roc_referable(dataset: str = "aptos") -> Path:
    """ROC curves for referable DR (grade >= 2) of M1-M4, with their AUC in the legend."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve

    fig, ax = plt.subplots(figsize=(5.6, 5))
    names = [("baseline", "M1 Baseline CNN"), ("mobilenet", "M2 MobileNetV2"),
             ("efficientnet", "M3 EfficientNetB0"), ("ensemble", "M4 Ensemble")]
    for colour, (run, label) in zip(PALETTE, names):
        table = pd.read_csv(evaluation_dir() / f"predictions_{run}_{dataset}.csv")
        truth = table["true"] >= config.REFERABLE_FROM_GRADE
        fpr, tpr, _ = roc_curve(truth, table["referable_score"])
        ax.plot(fpr, tpr, color=colour, linewidth=2,
                label=f"{label} (AUC {roc_auc_score(truth, table['referable_score']):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("False-positive rate (1 - specificity)")
    ax.set_ylabel("True-positive rate (sensitivity)")
    ax.set_title("Referable DR (grade ≥ 2), APTOS test set")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    _style_axes(ax)
    fig.tight_layout()
    path = config.FIGURES_DIR / "roc_referable.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _display_image(row, dataset: str = "aptos") -> np.ndarray:
    """The natural-colour (no Ben Graham) 224x224 version of a test image, for figures."""
    import cv2

    path = config.processed_dir(dataset, use_ben_graham=False) / f"{row['id_code']}.png"
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def _model_input(row, run: str, dataset: str = "aptos") -> np.ndarray:
    """The 224x224 image exactly as the run's model sees it."""
    import cv2

    path = config.processed_dir(dataset, RUNS[run]["ben_graham"]) / f"{row['id_code']}.png"
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB).astype("float32")


def save_failure_cases(run: str = "efficientnet", n: int = 10, dataset: str = "aptos") -> Path:
    """Save the ``n`` most confident wrong test predictions of a run, with their Grad-CAM.

    Writes ``failure_cases.csv`` (to fill the error-analysis table) and a grid
    figure: each case shows the photo and its Grad-CAM overlay.
    """
    import matplotlib.pyplot as plt

    from src.gradcam import gradcam, overlay

    table = pd.read_csv(evaluation_dir() / f"predictions_{run}_{dataset}.csv")
    probs = table[[f"p{g}" for g in range(config.NUM_CLASSES)]].to_numpy()
    table["confidence"] = probs.max(axis=1).round(4)
    wrong = table[table["true"] != table["pred"]].sort_values("confidence", ascending=False).head(n)
    wrong = wrong.assign(grade_distance=(wrong["true"] - wrong["pred"]).abs())
    columns = ["id_code", "true", "pred", "confidence", "grade_distance"]
    wrong[columns].to_csv(evaluation_dir() / "failure_cases.csv", index=False)

    model = load_trained_model(run)
    cols = 5
    rows = 2 * int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.75 * rows))
    for ax in axes.ravel():
        ax.axis("off")
    for k, (_, row) in enumerate(wrong.iterrows()):
        r, c = 2 * (k // cols), k % cols
        heatmap, _ = gradcam(model, _model_input(row, run, dataset))
        photo = _display_image(row, dataset)
        axes[r, c].imshow(photo)
        axes[r, c].set_title(f"#{k + 1} {row['id_code'][:8]}\ntrue {row['true']}, pred {row['pred']} "
                             f"({row['confidence']:.0%})", fontsize=8)
        axes[r + 1, c].imshow(overlay(photo, heatmap))
        axes[r + 1, c].set_title("Grad-CAM", fontsize=8)
    fig.suptitle(f"{RUNS[run]['label']}: the {len(wrong)} most confident wrong test predictions", fontsize=11)
    fig.tight_layout()
    path = config.FIGURES_DIR / "failure_cases.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_gradcam_grid(run: str = "efficientnet", per_grade: int = 2, dataset: str = "aptos") -> Path:
    """Grad-CAM of ``per_grade`` correct, most confident test predictions for every grade."""
    import matplotlib.pyplot as plt

    from src.gradcam import gradcam, overlay

    table = pd.read_csv(evaluation_dir() / f"predictions_{run}_{dataset}.csv")
    probs = table[[f"p{g}" for g in range(config.NUM_CLASSES)]].to_numpy()
    table["confidence"] = probs.max(axis=1)
    model = load_trained_model(run)
    fig, axes = plt.subplots(per_grade, config.NUM_CLASSES, figsize=(2.6 * config.NUM_CLASSES, 3.2 * per_grade))
    for ax in np.ravel(axes):
        ax.axis("off")
    for grade in range(config.NUM_CLASSES):
        correct = table[(table["true"] == grade) & (table["pred"] == grade)]
        for k, (_, row) in enumerate(correct.sort_values("confidence", ascending=False).head(per_grade).iterrows()):
            heatmap, _ = gradcam(model, _model_input(row, run, dataset))
            ax = axes[k, grade] if per_grade > 1 else axes[grade]
            ax.imshow(overlay(_display_image(row, dataset), heatmap))
            ax.set_title(f"Grade {grade}: {config.GRADE_NAMES[grade]}\n{row['id_code'][:8]} "
                         f"({row['confidence']:.0%})", fontsize=8)
    fig.suptitle(f"Grad-CAM, {RUNS[run]['label']}: correct test predictions per grade", fontsize=11)
    fig.tight_layout()
    path = config.FIGURES_DIR / "gradcam_grid.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def evaluate_all() -> pd.DataFrame:
    """Run E1-E4 on the test sets, save every table and figure, and return the metrics table."""
    import keras

    keras.utils.set_random_seed(config.SEED)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in RUNS:                                   # E1, E2, E3 on the APTOS test split
        if run != "efficientnet_idrid_ft":
            rows.append(evaluate_model(run, "aptos"))
    rows.append(evaluate_ensemble("aptos"))            # E1 row M4
    rows[-1]["ms_per_image_mac_cpu"] = round(
        sum(r["ms_per_image_mac_cpu"] for r in rows if r["run"] in ENSEMBLE), 2)
    rows.append(evaluate_model("efficientnet", "idrid", timing=False))           # E4 row 2
    rows.append(evaluate_model("efficientnet_idrid_ft", "idrid", timing=False))  # E4 row 3

    table = pd.DataFrame(rows)
    table.to_csv(evaluation_dir() / "test_metrics.csv", index=False)
    print(f"\nSaved {evaluation_dir() / 'test_metrics.csv'}")
    for path in (plot_confusion_matrices(), plot_roc_referable(), save_failure_cases(), save_gradcam_grid()):
        print(f"Saved {path}")
    return table


def main() -> None:
    """``python -m src.evaluate --all`` (everything) or ``--run NAME [--dataset idrid]``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--all", action="store_true", help="evaluate every model and save all figures")
    parser.add_argument("--run", choices=sorted(RUNS), help="evaluate one trained run")
    parser.add_argument("--dataset", default="aptos", choices=["aptos", "idrid"])
    args = parser.parse_args()
    if args.all:
        table = evaluate_all()
        print(table[["label", "test_set", "qwk", "accuracy", "macro_f1", "referable_sensitivity",
                     "referable_specificity", "referable_auc", "size_mb", "ms_per_image_mac_cpu"]]
              .to_string(index=False))
    elif args.run:
        print(json.dumps(evaluate_model(args.run, args.dataset), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
