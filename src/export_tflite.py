"""Lightweight model: convert the trained MobileNetV2 to TensorFlow Lite.

Dynamic-range quantisation stores the weights as 8-bit integers instead of
32-bit floats, so the file shrinks roughly 4x and runs faster on a CPU or
phone. The cost is a small loss of accuracy, which this script measures by
re-running the APTOS test split through both versions (success measure S4:
<= 5 MB, <= 100 ms per image, <= 0.02 QWK loss).

Run:  python -m src.export_tflite      (after the MobileNetV2 weights are trained)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import config

TFLITE_PATH = config.MODELS_DIR / "dr_mobilenet.tflite"
DEFAULT_WEIGHTS = config.MODELS_DIR / "mobilenet.weights.h5"


def convert_to_tflite(model, out_path: Path = TFLITE_PATH, quantize: bool = True) -> Path:
    """Convert a Keras model to a ``.tflite`` file and return its path.

    The model is first stripped of its augmentation block, exported as a
    TensorFlow SavedModel (inference graph, dropout off) and then converted;
    this route works with Keras 3, where converting the Keras object directly
    can fail.
    """
    import tempfile
    import tensorflow as tf

    from src.models import inference_model

    with tempfile.TemporaryDirectory() as tmp:
        # augmentation's random ops cannot be converted, so export the stripped copy
        inference_model(model).export(tmp, verbose=False)
        converter = tf.lite.TFLiteConverter.from_saved_model(tmp)
        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]   # dynamic-range quantisation
        tflite_bytes = converter.convert()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)
    return out_path


class TFLiteGrader:
    """Run a ``.tflite`` grading model on single images or batches."""

    def __init__(self, path: Path = TFLITE_PATH, threads: int = 1):
        import tensorflow as tf

        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=threads)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]

    def predict_one(self, image: np.ndarray) -> np.ndarray:
        """Return the 5 grade probabilities for one 224x224x3 image (pixels 0-255)."""
        batch = np.asarray(image, dtype=np.float32)[None]
        self.interpreter.set_tensor(self.input["index"], batch)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output["index"])[0]

    def predict(self, images: np.ndarray) -> np.ndarray:
        """Grade a batch of images one by one (the interpreter's input size is fixed at 1)."""
        return np.stack([self.predict_one(img) for img in images])


def time_per_image(predict_one, images: np.ndarray, warmup: int = 3) -> float:
    """Average milliseconds to grade one image (after a few warm-up runs)."""
    for img in images[:warmup]:
        predict_one(img)
    start = time.perf_counter()
    for img in images:
        predict_one(img)
    return 1000 * (time.perf_counter() - start) / len(images)


def compare_with_keras(model, tflite_path: Path, images: np.ndarray, labels: np.ndarray,
                       keras_path: Path = None) -> dict:
    """Size, speed and QWK of the Keras model versus its TFLite version on the same images."""
    from sklearn.metrics import accuracy_score, cohen_kappa_score

    grader = TFLiteGrader(tflite_path)
    keras_probs = model.predict(images, batch_size=config.BATCH_SIZE, verbose=0)
    lite_probs = grader.predict(images)
    keras_pred, lite_pred = keras_probs.argmax(1), lite_probs.argmax(1)

    sample = images[: min(50, len(images))]               # timing on a fixed subset
    keras_ms = time_per_image(lambda x: model(x[None], training=False), sample)
    lite_ms = time_per_image(grader.predict_one, sample)
    keras_mb = Path(keras_path).stat().st_size / 1e6 if keras_path else None

    result = {
        "images": int(len(images)),
        "keras_qwk": float(cohen_kappa_score(labels, keras_pred, weights="quadratic")),
        "tflite_qwk": float(cohen_kappa_score(labels, lite_pred, weights="quadratic")),
        "keras_accuracy": float(accuracy_score(labels, keras_pred)),
        "tflite_accuracy": float(accuracy_score(labels, lite_pred)),
        "prediction_agreement": float((keras_pred == lite_pred).mean()),
        "keras_size_mb": keras_mb,
        "tflite_size_mb": Path(tflite_path).stat().st_size / 1e6,
        "keras_ms_per_image": keras_ms,
        "tflite_ms_per_image": lite_ms,
    }
    result["qwk_loss"] = result["keras_qwk"] - result["tflite_qwk"]
    return result


def main() -> None:
    """Convert the trained MobileNetV2 and compare it with the Keras model on the test split."""
    import keras
    from src.data import get_split_datasets
    from src.models import build_mobilenet

    parser = argparse.ArgumentParser(description="Export MobileNetV2 to TFLite and measure the trade-off.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    keras.utils.set_random_seed(config.SEED)
    model = build_mobilenet(weights=None)              # architecture only; trained weights loaded next
    model.load_weights(args.weights)
    path = convert_to_tflite(model)
    print(f"Saved {path} ({path.stat().st_size / 1e6:.2f} MB)")

    test = get_split_datasets()["test"]
    images = np.concatenate([x.numpy() for x, _ in test])
    labels = np.concatenate([y.numpy().argmax(1) for _, y in test])
    result = compare_with_keras(model, path, images, labels, keras_path=args.weights)

    out = config.REPORTS_DIR / "tflite_comparison.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
