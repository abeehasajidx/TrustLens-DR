"""Tests for Member 1's modules: preprocessing, quality gate, split, class weights, tf.data."""

import numpy as np
import pytest

import config
from src import data, preprocess, quality
from tests.conftest import make_fake_fundus


# --------------------------------------------------------------------------
# preprocess.py
# --------------------------------------------------------------------------
def test_preprocess_image_shape_and_black_corners():
    """Output is 224x224x3 uint8 and the corners outside the circle are black."""
    out = preprocess.preprocess_image(make_fake_fundus(1, width=800, height=500))
    assert out.shape == (config.IMG_SIZE, config.IMG_SIZE, 3)
    assert out.dtype == np.uint8
    assert out[0, 0].sum() == 0 and out[-1, -1].sum() == 0


def test_crop_removes_black_border():
    """A photo with a wide black border is cropped to the retina's bounding box."""
    image = make_fake_fundus(2, width=900, height=500)
    cropped = preprocess.crop_black_border(image)
    assert cropped.shape[1] < image.shape[1]


def test_pad_to_square_keeps_content():
    """Padding makes the image square without shrinking it."""
    image = np.ones((100, 160, 3), dtype=np.uint8)
    padded = preprocess.pad_to_square(image)
    assert padded.shape[:2] == (160, 160)
    assert padded.sum() == image.sum()


def test_ben_graham_switch_changes_output():
    """The ablation switch really changes the image (E3 depends on it)."""
    image = make_fake_fundus(3)
    with_bg = preprocess.preprocess_image(image, use_ben_graham=True)
    without = preprocess.preprocess_image(image, use_ben_graham=False)
    assert not np.array_equal(with_bg, without)


def test_difference_hash_matches_identical_photos():
    """Identical photos share a hash; different photos (almost always) do not."""
    a = preprocess.standardise(make_fake_fundus(4, grade=3))
    b = preprocess.standardise(make_fake_fundus(5, grade=0))
    assert preprocess.difference_hash(a) == preprocess.difference_hash(a.copy())
    assert preprocess.difference_hash(a) != preprocess.difference_hash(b)


# --------------------------------------------------------------------------
# quality.py
# --------------------------------------------------------------------------
def test_quality_metrics_detect_blur_and_darkness():
    """Blurry photos score lower sharpness; dark photos score lower brightness."""
    sharp = quality.compute_quality_metrics(make_fake_fundus(6, grade=4))
    blurry = quality.compute_quality_metrics(make_fake_fundus(6, grade=4, blur=True))
    dark = quality.compute_quality_metrics(make_fake_fundus(6, grade=4, dark=True))
    assert blurry["blur"] < sharp["blur"]
    assert dark["brightness"] < sharp["brightness"]


def test_quality_gate_rejects_black_photo():
    """A photo with no retina is rejected with a clear reason."""
    thresholds = {"blur_min": 1.0, "brightness_min": 10.0, "overexposed_max": 0.5,
                  "retina_fraction_min": 0.3}
    result = quality.check_quality(np.zeros((300, 300, 3), dtype=np.uint8), thresholds)
    assert not result.ok
    assert result.message.startswith("RETAKE PHOTO: no retina")
    assert quality.check_quality(make_fake_fundus(7), thresholds).ok


# --------------------------------------------------------------------------
# data.py (end to end on the synthetic dataset)
# --------------------------------------------------------------------------
def test_full_pipeline_on_fake_data(fake_aptos):
    """Preprocess -> clean -> split -> weights -> thresholds, as the real run does."""
    df = data.load_metadata("aptos")
    meta = preprocess.preprocess_folder(df, "aptos", variants=(True, False))

    assert int((~meta["readable"]).sum()) == 1                          # the corrupt file
    assert (config.processed_dir("aptos", True) / "img000.png").exists()
    assert (config.processed_dir("aptos", False) / "img000.png").exists()

    dups = data.find_duplicates(meta)
    assert set(dups["id_code"]) == {"img000", "dup000"}

    train, val, test = data.make_splits(df)
    ids = [set(p["id_code"]) for p in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])  # no leakage
    assert "broken" not in set().union(*ids)                            # corrupt file removed
    assert not {"img000", "dup000"} <= set().union(*ids)                # only one copy kept
    assert len(train) + len(val) + len(test) == 50
    assert set(train["diagnosis"]) == set(range(5))                     # stratified

    again = data.make_splits(data.load_metadata("aptos"))               # saved split is re-used
    assert list(again[2]["id_code"]) == list(test["id_code"])

    weights = data.compute_class_weights(train["diagnosis"])
    assert set(weights) == set(range(5))

    thresholds = quality.fit_thresholds(meta[meta["id_code"].isin(train["id_code"])])
    assert thresholds["blur_min"] > 0


def test_make_dataset_batches(fake_aptos):
    """tf.data yields float images 0-255, one-hot labels and sample weights."""
    tf = pytest.importorskip("tensorflow")
    df = data.load_metadata("aptos")
    preprocess.preprocess_folder(df, "aptos")
    train, _, _ = data.make_splits(df)
    train = data.add_processed_paths(train)
    weights = data.compute_class_weights(train["diagnosis"])

    ds = data.make_dataset(train["processed_path"], train["diagnosis"], training=True,
                           class_weights=weights, batch_size=8)
    images, labels, sample_weights = next(iter(ds))
    assert images.shape == (8, config.IMG_SIZE, config.IMG_SIZE, 3)
    assert images.dtype == tf.float32 and float(tf.reduce_max(images)) <= 255.0
    assert labels.shape == (8, config.NUM_CLASSES)
    assert sample_weights.shape == (8,)

    reg = data.make_dataset(train["processed_path"], train["diagnosis"], head="regression", batch_size=8)
    _, reg_labels = next(iter(reg))
    assert reg_labels.dtype == tf.float32 and reg_labels.shape == (8,)


def test_ben_graham_has_no_dark_ring_and_black_background():
    """A retina cut flat at the top keeps a black band (not grey) and no dark ring at its edge."""
    image = make_fake_fundus(9, width=600, height=600, grade=0)
    image[:120] = 0                                            # cut the retina flat at the top
    out = preprocess.preprocess_image(image, use_ben_graham=True).astype(float)
    band = out[:20, 90:134]                                    # inside the circle, above the cut
    assert band.max() == 0
    mask = preprocess.retina_mask(preprocess.standardise(image))
    edge = (mask == 1) & (np.roll(mask, 3, axis=0) == 0)       # retina pixels just below the cut
    assert abs(out[edge].mean() - 128) < 25                    # near mid-grey, not a dark ring
