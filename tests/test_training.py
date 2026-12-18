"""Tests for Kinza's modules: EfficientNetB0 (softmax and regression), the M4 ensemble,
QWK threshold tuning and the two-phase training loop.

No pretrained weights are downloaded (``weights=None``) and training runs on the
synthetic fundus photos from ``conftest.py`` for one epoch per phase, so the
tests check the plumbing (files, logs, runs.csv), not accuracy.
"""

import json

import numpy as np
import pandas as pd
import pytest

keras = pytest.importorskip("keras")

import config  # noqa: E402
from src import data, models, preprocess, thresholds, train  # noqa: E402

RNG = np.random.default_rng(config.SEED)
IMAGES = RNG.uniform(0, 255, size=(4, config.IMG_SIZE, config.IMG_SIZE, 3)).astype("float32")


# --------------------------------------------------------------------------
# models.py: EfficientNetB0 and the ensemble
# --------------------------------------------------------------------------
@pytest.mark.parametrize("head, n_params, out_shape", [
    ("softmax", 4_061_096, (4, 5)),
    ("regression", 4_055_972, (4, 1)),
])
def test_efficientnet_heads(head, n_params, out_shape):
    """M3 and M3-R have the parameter counts reported in Table VII and the right outputs."""
    model = models.build_efficientnet(head=head, weights=None)
    assert model.count_params() == n_params
    assert model.predict(IMAGES, verbose=0).shape == out_shape
    backbone = models.get_backbone(model)
    assert backbone.name == "efficientnetb0" and not backbone.trainable


def test_build_model_rejects_regression_outside_efficientnet():
    """Only EfficientNetB0 has a regression variant (M3-R)."""
    with pytest.raises(ValueError):
        models.build_model("mobilenet", head="regression", weights=None)
    assert not models.is_transfer_model(models.build_model("baseline"))


def test_ensemble_is_mean_of_members():
    """M4 is exactly the average of its members' softmax outputs, so rows still sum to 1."""
    keras.utils.set_random_seed(config.SEED)
    a, b = models.build_baseline(), models.build_baseline()
    mean = models.ensemble_predict([a, b], IMAGES)
    expected = (a.predict(IMAGES, verbose=0) + b.predict(IMAGES, verbose=0)) / 2
    np.testing.assert_allclose(mean, expected, rtol=1e-5)
    np.testing.assert_allclose(mean.sum(axis=1), 1.0, rtol=1e-5)


def test_unfreeze_keeps_batchnorm_frozen():
    """Phase 2 unfreezes at most the top 30 backbone layers and never a BatchNorm layer."""
    model = models.build_efficientnet(weights=None)
    n = train.unfreeze_top_layers(model, 30)
    backbone = models.get_backbone(model)
    trainable = [layer for layer in backbone.layers if layer.trainable]
    assert 0 < n == len(trainable) <= 30
    assert not any(isinstance(layer, keras.layers.BatchNormalization) for layer in trainable)
    assert not backbone.layers[0].trainable


# --------------------------------------------------------------------------
# thresholds.py
# --------------------------------------------------------------------------
def test_default_thresholds_round_scores():
    """Starting cut-offs [0.5, 1.5, 2.5, 3.5] act like rounding, clipped to grades 0-4."""
    scores = np.array([-0.7, 0.49, 0.51, 1.6, 2.4, 3.2, 3.51, 6.0])
    assert thresholds.apply_thresholds(scores).tolist() == [0, 0, 1, 2, 2, 3, 4, 4]


def test_tuning_improves_qwk_on_biased_scores():
    """A model that under-predicts every grade by ~0.4 is fixed by moving the cut-offs down."""
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 5, 400)
    scores = labels - 0.45 + rng.normal(0, 0.15, 400)
    cuts, before, after = thresholds.tune_thresholds(scores, labels)
    assert after > before
    assert after == pytest.approx(thresholds.qwk(labels, thresholds.apply_thresholds(scores, cuts)))
    assert cuts == sorted(cuts) and len(cuts) == 4


def test_tuning_never_makes_qwk_worse():
    """With already-perfect scores the cut-offs stay as good as they were."""
    labels = np.repeat(np.arange(5), 20)
    _, before, after = thresholds.tune_thresholds(labels.astype(float), labels)
    assert before == pytest.approx(1.0) and after == pytest.approx(1.0)


def test_thresholds_round_trip(tmp_path, monkeypatch):
    """Saved cut-offs are read back unchanged; a missing file falls back to the defaults."""
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    thresholds.save_thresholds([0.4, 1.3, 2.6, 3.4], "demo", 0.7, 0.75)
    assert thresholds.load_thresholds("demo") == [0.4, 1.3, 2.6, 3.4]
    assert thresholds.load_thresholds("missing") == thresholds.DEFAULT_THRESHOLDS


# --------------------------------------------------------------------------
# train.py
# --------------------------------------------------------------------------
def test_run_names_are_unique_per_setting():
    """Each experiment setting gets its own run name, so no run overwrites another."""
    names = {
        train.run_name("efficientnet"),
        train.run_name("efficientnet", head="regression"),
        train.run_name("efficientnet", use_ben_graham=False),
        train.run_name("efficientnet", use_class_weights=False),
        train.run_name("efficientnet", use_ben_graham=False, use_class_weights=False),
        train.run_name("efficientnet", finetune_idrid=True),
    }
    assert len(names) == 6
    assert train.run_name("efficientnet", use_ben_graham=False) == "efficientnet_nobg"


@pytest.fixture()
def trained_setup(fake_aptos, tmp_path, monkeypatch):
    """Preprocess the synthetic photos and send every training output into tmp_path."""
    out = tmp_path / "out"
    monkeypatch.setattr(config, "MODELS_DIR", out / "models")
    monkeypatch.setattr(config, "LOGS_DIR", out / "reports" / "logs")
    monkeypatch.setattr(config, "RUNS_CSV", out / "reports" / "runs.csv")
    monkeypatch.setattr(config, "BATCH_SIZE", 8)
    df = data.load_metadata("aptos")
    preprocess.preprocess_folder(df, "aptos")
    return out


def test_baseline_run_writes_every_record(trained_setup):
    """One baseline epoch leaves weights, a CSV log, a learning-curve figure and a runs.csv row."""
    row = train.train_model("baseline", max_epochs=1)
    assert train.weights_path("baseline").exists()
    assert len(pd.read_csv(train.log_path("baseline"))) == 1
    assert (config.FIGURES_DIR / "learning_curves_baseline.png").exists()
    runs = pd.read_csv(config.RUNS_CSV)
    assert list(runs.columns) == train.RUNS_COLUMNS and runs.iloc[0]["run"] == "baseline"
    assert row["params_total"] == 423_877 and row["epochs_phase2"] == 0
    assert row["train_time_s"] > 0 and row["ms_per_image"] > 0
    assert 0 <= row["val_accuracy"] <= 1


def test_regression_two_phases_and_thresholds(trained_setup):
    """M3-R runs both phases into one log and saves cut-offs tuned on validation."""
    row = train.train_model("efficientnet", head="regression", weights=None, max_epochs=1)
    run = "efficientnet_regression"
    log = pd.read_csv(train.log_path(run))
    assert len(log) == 2 and log["epoch"].tolist() == [0, 1]          # phase 1 then phase 2
    assert row["epochs_phase1"] == 1 and row["epochs_phase2"] == 1
    saved = json.loads(thresholds.thresholds_path(run).read_text())
    assert saved["tuned_on"] == "validation split" and len(saved["thresholds"]) == 4
    assert json.loads(row["thresholds"]) == saved["thresholds"]
    assert row["params_trainable_final"] > row["params_total"] * 0.01  # top layers were unfrozen


def test_ablation_flags_change_run_and_data(trained_setup):
    """--no-class-weights trains without sample weights under its own run name."""
    row = train.train_model("baseline", use_class_weights=False, max_epochs=1, plot=False)
    assert row["run"] == "baseline_nocw" and row["class_weights"] is False
