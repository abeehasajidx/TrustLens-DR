"""Tests for Insha's modules: baseline CNN, MobileNetV2, MC Dropout and the TFLite export.

They use random images and no pretrained weights, so they need no data download.
"""

import numpy as np
import pytest

keras = pytest.importorskip("keras")

import config  # noqa: E402
from src import models  # noqa: E402

RNG = np.random.default_rng(config.SEED)
IMAGES = RNG.uniform(0, 255, size=(4, config.IMG_SIZE, config.IMG_SIZE, 3)).astype("float32")


@pytest.fixture(scope="module")
def baseline():
    keras.utils.set_random_seed(config.SEED)
    return models.build_baseline()


@pytest.fixture(scope="module")
def mobilenet():
    keras.utils.set_random_seed(config.SEED)
    return models.build_mobilenet(weights=None)


def test_baseline_shape_and_size(baseline):
    """Five probabilities per image that sum to 1; parameter count matches the report."""
    probs = baseline.predict(IMAGES, verbose=0)
    assert probs.shape == (4, config.NUM_CLASSES)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)
    assert baseline.count_params() == 423_877


def test_mobilenet_backbone_frozen(mobilenet):
    """Phase 1: the backbone is frozen, so only the small head is trainable."""
    counts = models.count_params(mobilenet)
    assert counts["total"] == 2_269_509
    assert counts["trainable"] < 10_000                     # BN head + Dense(5) only
    assert not models.get_backbone(mobilenet).trainable


def test_predictions_deterministic_without_mc(baseline):
    """Augmentation and dropout are off at prediction time."""
    models.set_mc_dropout(baseline, False)
    a = baseline.predict(IMAGES, verbose=0)
    b = baseline.predict(IMAGES, verbose=0)
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_mc_dropout_toggles_through_predict(baseline):
    """With MC on, repeated predict() calls differ; switching off restores determinism.

    Uses the baseline: an untrained MobileNetV2 without ImageNet weights outputs
    all-zero features, and dropout on zeros changes nothing.
    """
    assert models.set_mc_dropout(baseline, False) == 1
    off_1 = baseline.predict(IMAGES, verbose=0)             # compiles predict with MC off
    assert models.set_mc_dropout(baseline, True) == 1
    on_1 = baseline.predict(IMAGES, verbose=0)
    on_2 = baseline.predict(IMAGES, verbose=0)
    assert not np.allclose(on_1, on_2)                      # dropout really is active
    models.set_mc_dropout(baseline, False)
    off_2 = baseline.predict(IMAGES, verbose=0)
    np.testing.assert_allclose(off_1, off_2, rtol=1e-5)     # and really switched off again


def test_weights_round_trip(baseline, tmp_path):
    """Weights saved on one machine load into a freshly built model (Kaggle -> Mac)."""
    path = tmp_path / "baseline.weights.h5"
    baseline.save_weights(path)
    fresh = models.build_baseline()
    fresh.load_weights(path)
    np.testing.assert_allclose(baseline.predict(IMAGES, verbose=0), fresh.predict(IMAGES, verbose=0), rtol=1e-5)


def test_inference_model_shares_weights(baseline):
    """The stripped copy has no augmentation block and gives identical predictions."""
    stripped = models.inference_model(baseline)
    assert all(layer.name != "augmentation" for layer in stripped.layers)
    models.set_mc_dropout(baseline, False)
    np.testing.assert_allclose(stripped.predict(IMAGES, verbose=0), baseline.predict(IMAGES, verbose=0), rtol=1e-5)


def test_tflite_export(mobilenet, tmp_path):
    """The quantised TFLite file is small and gives valid probabilities close to Keras."""
    from src.export_tflite import TFLiteGrader, convert_to_tflite

    models.set_mc_dropout(mobilenet, False)
    path = convert_to_tflite(mobilenet, tmp_path / "m.tflite")
    assert path.stat().st_size < 5e6                        # S4: <= 5 MB
    lite = TFLiteGrader(path).predict(IMAGES)
    assert lite.shape == (4, config.NUM_CLASSES)
    np.testing.assert_allclose(lite.sum(axis=1), 1.0, rtol=1e-4)
    keras_probs = mobilenet.predict(IMAGES, verbose=0)
    assert np.abs(lite - keras_probs).max() < 0.05          # quantisation changes outputs only slightly
