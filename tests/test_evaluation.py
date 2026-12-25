"""Tests for Abeeha's modules: metrics, MC Dropout uncertainty, Grad-CAM and the decision logic.

They use synthetic labels, random images and untrained models (no pretrained
weights), so they need neither the datasets nor the trained weight files.
"""

import numpy as np
import pytest

keras = pytest.importorskip("keras")

import config  # noqa: E402
from src import evaluate, gradcam, models, predict, uncertainty  # noqa: E402

RNG = np.random.default_rng(config.SEED)
IMAGES = RNG.uniform(0, 255, size=(3, config.IMG_SIZE, config.IMG_SIZE, 3)).astype("float32")


@pytest.fixture(scope="module")
def baseline():
    keras.utils.set_random_seed(config.SEED)
    return models.build_baseline()


@pytest.fixture(scope="module")
def mobilenet():
    keras.utils.set_random_seed(config.SEED)
    return models.build_mobilenet(weights=None)


# ---------------------------------------------------------------- metrics
def test_perfect_predictions_score_one():
    y = np.array([0, 1, 2, 3, 4, 0, 2, 4])
    m = evaluate.compute_metrics(y, y, (y >= 2).astype(float))
    assert m["qwk"] == 1.0 and m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
    assert m["referable_sensitivity"] == 1.0 and m["referable_specificity"] == 1.0
    assert m["referable_auc"] == 1.0


def test_referable_counts():
    """Two referable eyes, one missed; three healthy eyes, one wrongly referred."""
    y_true = np.array([2, 4, 0, 0, 1])
    y_pred = np.array([2, 1, 0, 3, 1])
    m = evaluate.compute_metrics(y_true, y_pred, y_pred.astype(float))
    assert m["referable_sensitivity"] == 0.5
    assert m["referable_specificity"] == round(2 / 3, 4)


def test_referable_score_softmax_and_regression():
    probs = np.array([[0.5, 0.2, 0.1, 0.1, 0.1], [0.0, 0.0, 0.0, 0.0, 1.0]])
    np.testing.assert_allclose(evaluate.referable_score(probs), [0.3, 1.0])
    np.testing.assert_allclose(evaluate.referable_score(np.array([[2.3], [0.4]])), [2.3, 0.4])


def test_per_grade_table_has_every_grade():
    table = evaluate.per_grade_table([0, 1, 2, 3, 4, 4], [0, 1, 2, 2, 4, 3])
    assert list(table["grade"]) == [0, 1, 2, 3, 4]
    assert table.loc[3, "recall"] == 0.0


# ---------------------------------------------------------------- uncertainty
def test_entropy_limits():
    assert uncertainty.predictive_entropy(np.eye(5)[2]) == pytest.approx(0.0, abs=1e-9)
    assert uncertainty.predictive_entropy(np.full(5, 0.2)) == pytest.approx(np.log(5))


def test_threshold_keeps_requested_share():
    entropy = np.linspace(0, 1, 101)
    threshold = uncertainty.choose_threshold(entropy, keep=0.85)
    assert (entropy <= threshold).mean() == pytest.approx(0.85, abs=0.01)


def test_badge_colours():
    t = {"amber_above": 0.3, "refer_above": 0.6}
    assert [uncertainty.badge(e, t) for e in (0.1, 0.4, 0.9)] == ["green", "amber", "red"]


def test_risk_coverage_drops_the_most_uncertain():
    """If the wrong predictions are the most uncertain ones, referring them gives QWK 1."""
    y_true = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    y_pred = y_true.copy()
    y_pred[[3, 8]] = [0, 1]                          # two mistakes...
    entropy = np.full(10, 0.1)
    entropy[[3, 8]] = 1.0                            # ...that are the most uncertain
    curve = uncertainty.risk_coverage(y_true, y_pred, entropy, coverages=(1.0, 0.8))
    assert curve.loc[0, "qwk"] < 1.0
    assert curve.loc[1, "qwk"] == 1.0 and curve.loc[1, "images_kept"] == 8


def test_mc_predict_varies_and_switches_back_off(baseline):
    passes = uncertainty.mc_predict(baseline, IMAGES, passes=5)
    assert passes.shape == (5, len(IMAGES), config.NUM_CLASSES)
    np.testing.assert_allclose(passes.sum(axis=-1), 1.0, rtol=1e-5)
    assert passes.std(axis=0).max() > 0              # dropout really was on
    a, b = baseline.predict(IMAGES, verbose=0), baseline.predict(IMAGES, verbose=0)
    np.testing.assert_array_equal(a, b)              # and is off again afterwards


def test_decide_refers_uncertain_photos():
    thresholds = {"amber_above": 0.3, "refer_above": 0.6}
    sure = predict.decide(np.tile([[0.97, 0.01, 0.01, 0.005, 0.005]], (20, 1)), thresholds)
    assert sure["status"] == "graded" and sure["grade"] == 0 and not sure["referable"]
    unsure = predict.decide(np.tile([[0.2, 0.2, 0.2, 0.2, 0.2]], (20, 1)), thresholds)
    assert unsure["status"] == "uncertain" and unsure["badge"] == "red"


# ---------------------------------------------------------------- Grad-CAM
@pytest.mark.parametrize("fixture", ["baseline", "mobilenet"])
def test_gradcam_heatmap_shape_and_range(fixture, request):
    model = request.getfixturevalue(fixture)
    heatmap, output = gradcam.gradcam(model, IMAGES[0])
    assert heatmap.shape == (config.IMG_SIZE, config.IMG_SIZE)
    assert 0.0 <= heatmap.min() and heatmap.max() <= 1.0
    np.testing.assert_allclose(output, model.predict(IMAGES[:1], verbose=0)[0], rtol=1e-4, atol=1e-5)


def test_overlay_keeps_image_shape():
    image = IMAGES[0].astype(np.uint8)
    blended = gradcam.overlay(image, np.zeros((config.IMG_SIZE, config.IMG_SIZE)))
    assert blended.shape == image.shape and blended.dtype == np.uint8


# ---------------------------------------------------------------- quality gate in the pipeline
def test_dark_photo_is_rejected_before_any_model_runs():
    from tests.conftest import make_fake_fundus

    result = predict.predict(make_fake_fundus(1, dark=True), "efficientnet")
    assert result["status"] == "retake" and "grade" not in result
