"""TrustLens DR demo: a Gradio web app running the full pipeline on any retina photo.

Run locally (no internet needed once the models are in ``models/``):

    python app.py            then open http://127.0.0.1:7860

Screen (spec section 10): upload box with example images, model choice,
quality-gate result, grade with a confidence bar for all 5 grades, referable
yes/no, uncertainty badge (green / amber / red = refer to specialist), the
photo and its Grad-CAM overlay side by side, and the disclaimer footer.

The examples are IDRiD test photos from ``data/sample`` (APTOS photos are not
redistributed in this repository) plus a blurred and a darkened copy of one
of them, made at start-up, to show the quality gate rejecting a photo.
"""

import cv2
import gradio as gr
import numpy as np

import config
from src.predict import MODEL_CHOICES, predict

BADGES = {
    "green": ("#1aa37a", "✔ Low uncertainty"),
    "amber": ("#c98a12", "● Medium uncertainty"),
    "red": ("#d64545", "✖ High uncertainty: refer to specialist"),
}
# Example photos (IDRiD test images kept in the repo) chosen to show each outcome
# (true grades from data/sample/labels.csv; M3's result on each is noted for the demo script)
EXAMPLE_FILES = {
    "healthy": "idrid_test_IDRiD_071.jpg",        # true 0 -> grade 0, green badge
    "moderate": "idrid_test_IDRiD_091.jpg",       # true 2 -> grade 2, referable
    "proliferative": "idrid_test_IDRiD_057.jpg",  # true 4 -> graded 3 (IDRiD domain shift, E4)
    "borderline": "idrid_test_IDRiD_074.jpg",     # true 1 -> uncertain: refer to specialist
}
DEMO_DIR = config.DATA_DIR / "cache" / "demo"     # generated examples (git-ignored)


def make_quality_examples(source_name: str = EXAMPLE_FILES["healthy"]) -> list:
    """Write a blurred and a darkened copy of one sample photo (they should be rejected)."""
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(config.SAMPLE_DIR / source_name))
    blurry, dark = DEMO_DIR / "blurry_example.jpg", DEMO_DIR / "dark_example.jpg"
    cv2.imwrite(str(blurry), cv2.GaussianBlur(image, (0, 0), 12))
    cv2.imwrite(str(dark), (image * 0.12).astype(np.uint8))
    return [str(blurry), str(dark)]


def badge_html(colour: str, entropy: float) -> str:
    """Coloured badge with an icon and words, so the meaning never depends on colour alone."""
    hex_colour, text = BADGES[colour]
    return (f"<div style='padding:10px 14px;border-radius:8px;background:{hex_colour};color:white;"
            f"font-weight:600'>{text}<br><span style='font-weight:400'>entropy {entropy:.3f}</span></div>")


def run(image, model_label: str):
    """Gradio callback: run TrustLens and fill every output component."""
    if image is None:
        return "Upload a retina photo or pick an example.", None, "", None, None, ""
    model_name = next(k for k, v in MODEL_CHOICES.items() if v == model_label)
    result = predict(np.asarray(image, dtype=np.uint8), model_name)

    if result["status"] == "retake":
        details = f"**Quality gate:** {result['quality']}"
        return f"## Retake photo\n{result['message']}", None, "", image, None, details

    probabilities = {f"{g}: {config.GRADE_NAMES[g]}": p for g, p in enumerate(result["probabilities"])}
    if result["status"] == "uncertain":
        headline = (f"## Uncertain: refer to specialist\n"
                    f"<span style='color:#8c8c8c'>Best guess (not a diagnosis): grade {result['grade']}, "
                    f"{result['grade_name']}</span>")
    else:
        headline = (f"## Grade {result['grade']}: {result['grade_name']}\n"
                    f"Confidence {result['confidence']:.0%} · Referable DR: "
                    f"**{'Yes' if result['referable'] else 'No'}**")
    details = (f"**Quality gate:** {result['quality']}  \n"
               f"**Referable (grade ≥ 2):** {'Yes' if result['referable'] else 'No'}  \n"
               f"**Uncertainty:** entropy {result['entropy']:.3f}, spread of top grade "
               f"{result['top_class_std']:.3f} ({config.MC_PASSES if model_name != 'tflite' else 1} passes)  \n"
               f"**Model:** {result['model']} · {result['ms']:.0f} ms  \n"
               f"**Heatmap from:** {result.get('explained_by', '')}")
    return (headline, probabilities, badge_html(result["badge"], result["entropy"]),
            result["display_image"], result.get("heatmap_image"), details)


def build_app() -> gr.Blocks:
    """Lay out the TrustLens screen."""
    examples = [[str(config.SAMPLE_DIR / f), MODEL_CHOICES["efficientnet"]] for f in EXAMPLE_FILES.values()]
    examples += [[p, MODEL_CHOICES["efficientnet"]] for p in make_quality_examples()]

    with gr.Blocks(title="TrustLens DR") as app:
        gr.Markdown("# TrustLens DR\nDiabetic retinopathy grading that checks photo quality, "
                    "says when it is unsure, and shows where it looked.")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="numpy", label="Retina photo", height=320)
                model = gr.Dropdown(list(MODEL_CHOICES.values()), value=MODEL_CHOICES["efficientnet"],
                                    label="Model")
                button = gr.Button("Run TrustLens", variant="primary")
                gr.Examples(examples, inputs=[image, model], label="Examples (IDRiD test photos)")
            with gr.Column(scale=1):
                headline = gr.Markdown()
                badge = gr.HTML()
                probabilities = gr.Label(num_top_classes=config.NUM_CLASSES, label="Grade probabilities")
                details = gr.Markdown()
        with gr.Row():
            photo = gr.Image(label="Photo (224 × 224)", height=300)
            heatmap = gr.Image(label="Grad-CAM: where the model looked", height=300)
        gr.Markdown("<center><b>Research prototype. Not a medical device.</b></center>")
        button.click(run, inputs=[image, model], outputs=[headline, probabilities, badge, photo, heatmap, details])
    return app


if __name__ == "__main__":
    build_app().launch()
