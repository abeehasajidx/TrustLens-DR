"""Training for every TrustLens DR model (M1, M2, M3, M3-R), the E3 ablation and the IDRiD fine-tune.

* M1 (baseline) trains in one phase.
* M2, M3 and M3-R train in two phases: phase 1 trains only the new head on a
  frozen backbone; phase 2 unfreezes the top ~30 backbone layers (BatchNorm
  stays frozen) and continues at a 100x lower learning rate.
* Every run logs its epochs to ``reports/logs/<run>.csv`` (CSVLogger), keeps
  its best weights in ``models/<run>.weights.h5``, draws its learning curves,
  and appends one row to ``reports/runs.csv``: hyperparameters, parameter
  count, training time, inference time per image, size and validation scores.
* The test split is not touched here; ``evaluate.py`` uses it once at the end.

Examples::

    python -m src.train --model baseline
    python -m src.train --model mobilenet
    python -m src.train --model efficientnet
    python -m src.train --model efficientnet --head regression
    python -m src.train --model efficientnet --no-ben-graham --no-class-weights   # E3
    python -m src.train --model efficientnet --finetune-idrid                     # E4
    python -m src.train --plot-only                                               # redraw curves
"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config

RUNS_COLUMNS = [
    "timestamp", "run", "model", "head", "ben_graham", "class_weights", "dataset", "debug",
    "device", "params_total", "params_trainable_final", "epochs_phase1", "epochs_phase2",
    "best_val_loss", "val_qwk", "val_accuracy", "val_macro_f1", "thresholds",
    "train_time_s", "ms_per_image", "weights_mb", "lr_phase1", "lr_phase2", "batch_size", "seed",
]


# --------------------------------------------------------------------------
# Setup helpers
# --------------------------------------------------------------------------
def set_reproducible(seed: int = config.SEED) -> None:
    """Seed Python, NumPy and TensorFlow in one call and ask for deterministic ops."""
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(seed)
    if config.DETERMINISTIC:
        tf.config.experimental.enable_op_determinism()


def device_name() -> str:
    """``"GPU"`` if TensorFlow sees a GPU, otherwise ``"CPU"`` (recorded with every timing)."""
    import tensorflow as tf

    return "GPU" if tf.config.list_physical_devices("GPU") else "CPU"


def run_name(model_name: str, head: str = "softmax", use_ben_graham: bool = True,
             use_class_weights: bool = True, finetune_idrid: bool = False) -> str:
    """Build a unique, readable run name, e.g. ``efficientnet_nobg_nocw`` for an ablation run."""
    name = model_name + ("_regression" if head == "regression" else "")
    if not use_ben_graham:
        name += "_nobg"
    if not use_class_weights:
        name += "_nocw"
    if finetune_idrid:
        name += "_idrid_ft"
    return name


def weights_path(run: str) -> Path:
    """File holding the best weights of a run (weights only, so Kaggle and Mac Keras can differ)."""
    return config.MODELS_DIR / f"{run}.weights.h5"


def log_path(run: str) -> Path:
    """Per-epoch CSV log of a run (the learning curves)."""
    return config.LOGS_DIR / f"{run}.csv"


# --------------------------------------------------------------------------
# Compiling, callbacks and unfreezing
# --------------------------------------------------------------------------
def compile_model(model, learning_rate: float, head: str = "softmax") -> None:
    """Adam + categorical cross-entropy with label smoothing 0.1 (softmax) or Huber (regression)."""
    import keras

    if head == "softmax":
        loss = keras.losses.CategoricalCrossentropy(label_smoothing=config.LABEL_SMOOTHING)
        metrics = ["accuracy"]
    else:
        loss = keras.losses.Huber()
        metrics = ["mae"]                      # mean absolute error, in grades
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss=loss, metrics=metrics)


def make_callbacks(run: str, best_so_far: float = None, append_log: bool = False) -> list:
    """The four callbacks used by every run (spec section 6).

    Args:
        run: run name (sets the checkpoint and log file names).
        best_so_far: best validation loss of an earlier phase; the checkpoint
            only overwrites the file when phase 2 beats it.
        append_log: continue the same CSV log in phase 2.
    """
    import keras

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.EARLY_STOPPING_PATIENCE,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=config.REDUCE_LR_FACTOR,
                                          patience=config.REDUCE_LR_PATIENCE,
                                          min_lr=config.REDUCE_LR_MIN, verbose=1),
        keras.callbacks.ModelCheckpoint(str(weights_path(run)), monitor="val_loss",
                                        save_best_only=True, save_weights_only=True,
                                        initial_value_threshold=best_so_far, verbose=0),
        keras.callbacks.CSVLogger(str(log_path(run)), append=append_log),
    ]


def unfreeze_top_layers(model, n_layers: int) -> int:
    """Phase 2: make the last ``n_layers`` of the backbone trainable, BatchNorm excluded.

    BatchNorm layers stay frozen (and so keep using their ImageNet statistics),
    because updating them with batches of 32 images usually hurts accuracy.

    Returns:
        How many backbone layers became trainable.
    """
    import keras

    from src.models import get_backbone

    backbone = get_backbone(model)
    backbone.trainable = True
    unfrozen = 0
    for i, layer in enumerate(backbone.layers):
        in_top = i >= len(backbone.layers) - n_layers
        layer.trainable = in_top and not isinstance(layer, keras.layers.BatchNormalization)
        unfrozen += int(layer.trainable)
    return unfrozen


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_data(head: str, use_ben_graham: bool, use_class_weights: bool,
              finetune_idrid: bool = False) -> dict:
    """Train and validation datasets for a run (APTOS, or IDRiD train for the fine-tune).

    For the fine-tune, 15% of IDRiD's official train split (stratified, seed
    42) is held out to drive early stopping; IDRiD test stays untouched for E4.
    """
    from sklearn.model_selection import train_test_split

    from src import data

    if not finetune_idrid:
        return data.get_split_datasets(head=head, use_ben_graham=use_ben_graham,
                                       use_class_weights=use_class_weights)

    idrid_train, _, _ = data.make_splits(data.load_metadata("idrid"), dataset="idrid")
    idrid_train = data.add_processed_paths(idrid_train, "idrid", use_ben_graham)
    train_df, val_df = train_test_split(idrid_train, test_size=config.IDRID_FINETUNE_VAL_FRACTION,
                                        stratify=idrid_train["diagnosis"], random_state=config.SEED)
    weights = data.compute_class_weights(train_df["diagnosis"]) if use_class_weights else None
    return {
        "train": data.make_dataset(train_df["processed_path"], train_df["diagnosis"],
                                   training=True, head=head, class_weights=weights),
        "val": data.make_dataset(val_df["processed_path"], val_df["diagnosis"], head=head),
        "train_df": train_df.reset_index(drop=True), "val_df": val_df.reset_index(drop=True),
        "class_weights": weights,
    }


# --------------------------------------------------------------------------
# Measurements recorded for every run
# --------------------------------------------------------------------------
def validation_scores(model, val_ds, val_labels, head: str, run: str) -> dict:
    """QWK, accuracy and macro-F1 on the validation split.

    For the regression head the four cut-offs are tuned here, on the same
    validation predictions, and saved for ``evaluate.py``.
    """
    from sklearn.metrics import accuracy_score, f1_score

    from src import thresholds as th

    outputs = model.predict(val_ds, verbose=0)
    labels = np.asarray(val_labels, dtype=int)
    cuts = ""
    if head == "softmax":
        preds = outputs.argmax(axis=1)
    else:
        cut_list, before, after = th.tune_thresholds(outputs.reshape(-1), labels)
        th.save_thresholds(cut_list, run, before, after)
        print(f"Tuned cut-offs {cut_list}: validation QWK {before:.4f} -> {after:.4f}")
        preds = th.apply_thresholds(outputs, cut_list)
        cuts = json.dumps(cut_list)
    return {
        "val_qwk": round(th.qwk(labels, preds), 4),
        "val_accuracy": round(float(accuracy_score(labels, preds)), 4),
        "val_macro_f1": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4),
        "thresholds": cuts,
    }


def time_per_image(model, n_images: int = config.TIMING_IMAGES) -> float:
    """Average milliseconds to grade one image (batch of 1, after 3 warm-up calls).

    The augmentation block is removed first because it does nothing at
    prediction time. Real deployments grade one photo at a time, so batch
    size 1 is the honest number.
    """
    from src.models import inference_model

    infer = inference_model(model)
    image = np.random.default_rng(config.SEED).uniform(
        0, 255, (1, config.IMG_SIZE, config.IMG_SIZE, 3)).astype("float32")
    for _ in range(3):
        infer.predict_on_batch(image)
    start = time.perf_counter()
    for _ in range(n_images):
        infer.predict_on_batch(image)
    return round((time.perf_counter() - start) * 1000 / n_images, 2)


def append_run(row: dict) -> None:
    """Append one row to ``reports/runs.csv`` (the source of the results tables)."""
    config.RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_file = not config.RUNS_CSV.exists()
    with open(config.RUNS_CSV, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUNS_COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def _fit(model, splits, epochs: int, initial_epoch: int, callbacks: list):
    """``model.fit`` on the run's train/validation datasets; returns the epochs actually run."""
    history = model.fit(splits["train"], validation_data=splits["val"], epochs=initial_epoch + epochs,
                        initial_epoch=initial_epoch, callbacks=callbacks, verbose=2)
    return len(history.history["loss"]), min(history.history["val_loss"])


def train_model(model_name: str, phase: str = "all", head: str = "softmax",
                use_ben_graham: bool = None, use_class_weights: bool = None,
                finetune_idrid: bool = False, weights: str = "imagenet",
                max_epochs: int = None, plot: bool = True) -> dict:
    """Train one model and record the run (the function the brief asks for by name).

    Args:
        model_name: ``"baseline"``, ``"mobilenet"`` or ``"efficientnet"``.
        phase: ``"all"`` (both phases), ``"1"`` (frozen backbone only) or
            ``"2"`` (fine-tune only, starting from the saved phase-1 weights;
            handy when a Kaggle session ends between the phases).
        head: ``"softmax"`` or ``"regression"`` (EfficientNet only).
        use_ben_graham, use_class_weights: E3 ablation switches (default: config).
        finetune_idrid: E4: start from the trained M3 weights and fine-tune on IDRiD train.
        weights: ``"imagenet"``, or ``None`` for quick tests.
        max_epochs: cap on the epochs of each phase (debugging only).
        plot: draw the learning-curve figure at the end.

    Returns:
        The row written to ``reports/runs.csv``.
    """
    from src import models

    if use_ben_graham is None:
        use_ben_graham = config.USE_BEN_GRAHAM
    if use_class_weights is None:
        use_class_weights = config.USE_CLASS_WEIGHTS
    if phase not in ("all", "1", "2"):
        raise ValueError("phase must be 'all', '1' or '2'")
    if finetune_idrid and model_name != "efficientnet":
        raise ValueError("The IDRiD fine-tune (E4) starts from M3 EfficientNetB0")

    config.ensure_dirs()
    set_reproducible()
    run = run_name(model_name, head, use_ben_graham, use_class_weights, finetune_idrid)
    cap = (lambda n: min(n, max_epochs)) if max_epochs else (lambda n: n)
    print(f"=== Run {run} on {device_name()} ===")

    splits = load_data(head, use_ben_graham, use_class_weights, finetune_idrid)
    model = models.build_model(model_name, head=head, weights=weights)
    transfer = models.is_transfer_model(model)
    p1 = config.HYPERPARAMS["baseline" if not transfer else "transfer_phase1"]
    p2 = config.HYPERPARAMS["transfer_phase2"]
    epochs1 = epochs2 = 0
    best = None
    start = time.perf_counter()

    if finetune_idrid:
        # E4: continue from the trained M3, already past phase 1, at the fine-tune learning rate
        model.load_weights(weights_path(run_name("efficientnet")))
        unfreeze_top_layers(model, p2["unfreeze_last"])
        ft = config.HYPERPARAMS["idrid_finetune"]
        compile_model(model, ft["lr"], head)
        epochs2, best = _fit(model, splits, cap(ft["epochs"]), 0, make_callbacks(run))
        p2 = {**p2, "lr": ft["lr"]}
    else:
        if phase in ("all", "1"):
            compile_model(model, p1["lr"], head)
            epochs1, best = _fit(model, splits, cap(p1["epochs"]), 0, make_callbacks(run))
        if transfer and phase in ("all", "2"):
            if phase == "2":
                model.load_weights(weights_path(run))         # resume from saved phase 1
                epochs1, best = _logged_epochs(run)
            n = unfreeze_top_layers(model, p2["unfreeze_last"])
            print(f"Phase 2: {n} backbone layers unfrozen (BatchNorm kept frozen)")
            compile_model(model, p2["lr"], head)              # recompile after changing trainable
            epochs2, best2 = _fit(model, splits, cap(p2["epochs"]), epochs1,
                                  make_callbacks(run, best_so_far=best, append_log=True))
            best = best2 if best is None else min(best, best2)
    train_time = time.perf_counter() - start

    model.load_weights(weights_path(run))      # best epoch of the whole run, either phase
    counts = models.count_params(model)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"), "run": run,
        "model": model_name, "head": head, "ben_graham": use_ben_graham,
        "class_weights": use_class_weights, "dataset": "idrid" if finetune_idrid else "aptos",
        "debug": config.DEBUG, "device": device_name(),
        "params_total": counts["total"], "params_trainable_final": counts["trainable"],
        "epochs_phase1": epochs1, "epochs_phase2": epochs2,
        "best_val_loss": round(float(best), 4) if best is not None else "",
        **validation_scores(model, splits["val"], splits["val_df"]["diagnosis"], head, run),
        "train_time_s": round(train_time, 1), "ms_per_image": time_per_image(model),
        "weights_mb": round(weights_path(run).stat().st_size / 1e6, 2),
        "lr_phase1": "" if finetune_idrid else p1["lr"], "lr_phase2": p2["lr"] if transfer else "",
        "batch_size": config.BATCH_SIZE, "seed": config.SEED,
    }
    append_run(row)
    if plot:
        plot_learning_curves([run], config.FIGURES_DIR / f"learning_curves_{run}.png")
    print(json.dumps(row, indent=2, default=str))
    return row


def _logged_epochs(run: str) -> tuple:
    """Epochs already in a run's CSV log and their best val_loss (where phase 2 continues from)."""
    path = log_path(run)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run phase 1 before --phase 2")
    log = pd.read_csv(path)
    return len(log), float(log["val_loss"].min())


# --------------------------------------------------------------------------
# Learning curves
# --------------------------------------------------------------------------
TRAIN_COLOUR, VAL_COLOUR = "#257de0", "#e8833a"     # same blue/orange as the EDA figures


def plot_learning_curves(runs: list, out_path: Path) -> Path:
    """Loss and accuracy (or MAE for regression), train vs validation, one row per run.

    A dashed vertical line marks where phase 2 (fine-tuning) started.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [r for r in runs if log_path(r).exists()]
    if not runs:
        raise FileNotFoundError("No training logs found in " + str(config.LOGS_DIR))
    phase1 = _phase1_epochs()
    fig, axes = plt.subplots(len(runs), 2, figsize=(10, 2.6 * len(runs)), squeeze=False)
    for row_axes, run in zip(axes, runs):
        log = pd.read_csv(log_path(run))
        epochs = log["epoch"] + 1
        metric = "accuracy" if "accuracy" in log else "mae"
        for ax, key, label in ((row_axes[0], "loss", "Loss"), (row_axes[1], metric, metric.upper()
                                                                 if metric == "mae" else "Accuracy")):
            ax.plot(epochs, log[key], color=TRAIN_COLOUR, linewidth=2, label="train")
            ax.plot(epochs, log[f"val_{key}"], color=VAL_COLOUR, linewidth=2, label="validation")
            if phase1.get(run):
                ax.axvline(phase1[run] + 0.5, color="grey", linestyle="--", linewidth=1)
                ax.text(phase1[run] + 0.6, 0.97, "phase 2", transform=ax.get_xaxis_transform(),
                        fontsize=8, color="grey", va="top")
            ax.set_title(f"{run}: {label}", fontsize=10)
            ax.set_xlabel("epoch")
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        row_axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def _phase1_epochs() -> dict:
    """``{run: phase-1 epochs}`` from runs.csv (latest row per run), for the phase-2 marker."""
    if not config.RUNS_CSV.exists():
        return {}
    runs = pd.read_csv(config.RUNS_CSV).drop_duplicates("run", keep="last")
    return {r.run: int(r.epochs_phase1) for r in runs.itertuples()
            if r.epochs_phase2 and not pd.isna(r.epochs_phase2) and int(r.epochs_phase2) > 0
            and int(r.epochs_phase1) > 0}


def plot_all() -> None:
    """Fig. 2 (M1, M2, M3) and Appendix A (every run that has a log)."""
    plot_learning_curves(["baseline", "mobilenet", "efficientnet"],
                         config.FIGURES_DIR / "learning_curves.png")
    every_run = sorted(p.stem for p in config.LOGS_DIR.glob("*.csv"))
    plot_learning_curves(every_run, config.FIGURES_DIR / "learning_curves_all_runs.png")


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def main() -> None:
    """Parse the command line and train one run (or only redraw the learning curves)."""
    parser = argparse.ArgumentParser(description="Train a TrustLens DR model.")
    parser.add_argument("--model", choices=["baseline", "mobilenet", "efficientnet"])
    parser.add_argument("--head", choices=["softmax", "regression"], default="softmax")
    parser.add_argument("--phase", choices=["all", "1", "2"], default="all",
                        help="'2' resumes fine-tuning from saved phase-1 weights")
    parser.add_argument("--no-ben-graham", action="store_true", help="E3: plain preprocessing")
    parser.add_argument("--no-class-weights", action="store_true", help="E3: no class weights")
    parser.add_argument("--finetune-idrid", action="store_true",
                        help="E4: fine-tune the trained M3 on IDRiD train")
    parser.add_argument("--max-epochs", type=int, help="cap epochs per phase (debugging)")
    parser.add_argument("--plot-only", action="store_true",
                        help="only redraw Fig. 2 and Appendix A from the saved logs")
    args = parser.parse_args()

    if args.plot_only:
        plot_all()
        return
    if not args.model:
        parser.error("--model is required unless --plot-only is given")
    train_model(args.model, phase=args.phase, head=args.head,
                use_ben_graham=False if args.no_ben_graham else None,      # None: config default
                use_class_weights=False if args.no_class_weights else None,
                finetune_idrid=args.finetune_idrid, max_epochs=args.max_epochs)


if __name__ == "__main__":
    main()
