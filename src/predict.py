"""The full TrustLens pipeline for one photo: quality gate -> grade -> uncertainty -> heatmap.

Decision logic (spec section 9.5):

1. The quality gate fails             -> "Retake photo: <reason>" and no grade.
2. MC Dropout entropy is too high      -> "Uncertain: refer to specialist", with the
                                          best-guess grade shown only as a hint.
3. Otherwise                           -> grade, confidence, referable yes/no and a
                                          Grad-CAM overlay.

Models offered (the app's dropdown): EfficientNetB0 (M3, default), MobileNetV2
(M2), the M2 + M3 ensemble (M4) and the 2.5 MB TFLite version of M2. TFLite
has no dropout at run time, so its uncertainty is the entropy of a single
prediction, with its own threshold. The ensemble is explained with M3's
heatmap and TFLite with M2's (same weights).

Use:
    >>> from src.predict import predict
    >>> result = predict("data/sample/idrid_test_IDRiD_001.jpg")
    >>> result["status"], result["message"]

Command line:  python -m src.predict PATH [--model efficientnet|mobilenet|ensemble|tflite]
"""

import argparse
import json
import time
from functools import lru_cache

import numpy as np

import config

MODEL_CHOICES = {
    "efficientnet": "EfficientNetB0 (M3)",
    "mobilenet": "MobileNetV2 (M2)",
    "ensemble": "Ensemble M2 + M3 (M4)",
    "tflite": "MobileNetV2 TFLite (M2, 2.5 MB)",
}
EXPLAINED_BY = {"efficientnet": "efficientnet", "mobilenet": "mobilenet",
                "ensemble": "efficientnet", "tflite": "mobilenet"}


@lru_cache(maxsize=1)
def _tflite_grader():
    """The TFLite interpreter (loaded once; one thread, as on a phone)."""
    from src.export_tflite import TFLITE_PATH, TFLiteGrader

    return TFLiteGrader(TFLITE_PATH, threads=1)


def grade_passes(image: np.ndarray, model_name: str) -> np.ndarray:
    """Probabilities of every MC Dropout pass for one preprocessed image: shape (passes, 5)."""
    from src.evaluate import ENSEMBLE, load_trained_model
    from src.uncertainty import mc_predict

    batch = np.asarray(image, dtype="float32")[None]
    if model_name == "tflite":
        return _tflite_grader().predict_one(image)[None]
    if model_name == "ensemble":
        return np.mean([mc_predict(load_trained_model(r), batch)[:, 0, :] for r in ENSEMBLE], axis=0)
    if model_name in ("efficientnet", "mobilenet"):
        return mc_predict(load_trained_model(model_name), batch)[:, 0, :]
    raise ValueError(f"Unknown model: {model_name!r} (choose from {sorted(MODEL_CHOICES)})")


def decide(passes: np.ndarray, thresholds: dict) -> dict:
    """Turn the passes into the decision shown to the user (no images involved).

    Args:
        passes: probabilities of each pass, shape (passes, 5).
        thresholds: this model's ``refer_above`` and ``amber_above`` entropy cut-offs.
    """
    from src.uncertainty import badge, summarise_passes

    summary = summarise_passes(np.asarray(passes)[:, None, :])
    probs = summary["mean"][0]
    grade, entropy = int(summary["grade"][0]), float(summary["entropy"][0])
    colour = badge(entropy, thresholds)
    uncertain = colour == "red"
    return {
        "status": "uncertain" if uncertain else "graded",
        "message": ("UNCERTAIN: refer to specialist" if uncertain
                    else f"Grade {grade}: {config.GRADE_NAMES[grade]}"),
        "grade": grade,
        "grade_name": config.GRADE_NAMES[grade],
        "confidence": round(float(probs[grade]), 4),
        "probabilities": [round(float(p), 4) for p in probs],
        "referable": grade >= config.REFERABLE_FROM_GRADE,
        "entropy": round(entropy, 4),
        "top_class_std": round(float(summary["top_std"][0]), 4),
        "badge": colour,
    }


def predict(source, model_name: str = "efficientnet", explain: bool = True) -> dict:
    """Run TrustLens on one photo (file path or RGB uint8 array, e.g. an app upload).

    Returns a dict with ``status`` (``retake`` / ``uncertain`` / ``graded``), the
    message for the user, the quality-gate result and, unless the photo was
    rejected, the grade, probabilities, referable flag, entropy, badge colour,
    the natural-colour 224x224 image and (if ``explain``) its Grad-CAM overlay.
    """
    from src.preprocess import preprocess_image
    from src.quality import check_quality
    from src.uncertainty import load_app_thresholds

    start = time.perf_counter()
    quality = check_quality(source)
    result = {"model": MODEL_CHOICES[model_name], "quality": quality.message,
              "quality_metrics": {k: round(float(v), 4) for k, v in quality.metrics.items()}}
    if not quality.ok:
        result.update(status="retake", message=f"Retake photo: {quality.reason}")
        return result

    image = preprocess_image(source, use_ben_graham=True)        # what the models were trained on
    display = preprocess_image(source, use_ben_graham=False)     # natural colours for the screen
    passes = grade_passes(image, model_name)
    result.update(decide(passes, load_app_thresholds()[model_name]))
    result["ms"] = round((time.perf_counter() - start) * 1000, 1)
    result["display_image"] = display
    if explain:
        from src.evaluate import load_trained_model
        from src.gradcam import gradcam, overlay

        explainer = EXPLAINED_BY[model_name]
        heatmap, _ = gradcam(load_trained_model(explainer), image, class_index=result["grade"])
        result["heatmap_image"] = overlay(display, heatmap)
        result["explained_by"] = MODEL_CHOICES[explainer]
    return result


def main() -> None:
    """Print the TrustLens result for one photo (without the images)."""
    parser = argparse.ArgumentParser(description="TrustLens DR prediction for one photo")
    parser.add_argument("path", help="retina photo (jpg/png)")
    parser.add_argument("--model", default="efficientnet", choices=sorted(MODEL_CHOICES))
    args = parser.parse_args()
    result = predict(args.path, args.model, explain=False)
    result.pop("display_image", None)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
