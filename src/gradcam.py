"""Grad-CAM heatmaps: which parts of the photo pushed the model towards its grade.

Grad-CAM (Selvaraju et al., 2017) takes the last convolutional feature maps,
weights each map by how much it raises the predicted grade (the average
gradient of the grade's score with respect to that map), adds the weighted
maps, keeps the positive part and scales the result up to 224x224.

The models are Keras Sequential models with the pretrained backbone nested
inside, so the backbone's last convolutional layer cannot be reached from the
outer model's graph. ``_forward`` therefore runs the layers one by one: the
backbone through a small helper model that returns both its last feature maps
and its output, every other layer as usual.

* ``gradcam(model, image)``      -> 224x224 heatmap in [0, 1] and the model output
* ``overlay(image, heatmap)``    -> RGB image with the heatmap blended on top

Check from the spec: on correct grade 3-4 images the heat should sit on
haemorrhages and exudates, not on the optic disc or the black border.
"""

import cv2
import numpy as np

import config

# Last convolutional layer used for Grad-CAM in each backbone (and in the baseline CNN)
TARGET_LAYERS = {
    "efficientnetb0": "top_activation",
    "mobilenetv2_1.00_224": "out_relu",
}
BASELINE_TARGET = "block4_relu"      # last ReLU before the final pooling in M1

_helper_models = {}                  # backbone id -> helper model (built once per backbone)


def _backbone_helper(backbone):
    """Helper model returning (last feature maps, backbone output) for a pretrained backbone."""
    import keras

    key = id(backbone)
    if key not in _helper_models:
        target = TARGET_LAYERS.get(backbone.name)
        if target is None:
            raise ValueError(f"No Grad-CAM layer known for backbone {backbone.name!r}")
        conv = backbone.get_layer(target)
        _helper_models[key] = keras.Model(backbone.inputs, [conv.output, backbone.output])
    return _helper_models[key]


def _forward(model, images):
    """Run ``model`` layer by layer; return (feature maps used for Grad-CAM, model output).

    The augmentation block is skipped (it does nothing at prediction time) and
    every layer runs in inference mode, so BatchNorm uses its stored statistics
    and dropout is off (unless MC Dropout was switched on on purpose).
    """
    from src.models import get_backbone, is_transfer_model

    backbone = get_backbone(model) if is_transfer_model(model) else None
    feature_maps, x = None, images
    for layer in model.layers:
        if layer.name == "augmentation":
            continue
        if layer is backbone:
            feature_maps, x = _backbone_helper(backbone)([x], training=False)   # inputs as a list, like the helper
        else:
            x = layer(x, training=False)
            if backbone is None and layer.name == BASELINE_TARGET:
                feature_maps = x
    if feature_maps is None:
        raise ValueError(f"{model.name}: Grad-CAM layer not found")
    return feature_maps, x


def gradcam(model, image: np.ndarray, class_index: int = None) -> tuple:
    """Grad-CAM heatmap for one preprocessed 224x224x3 image (pixels 0-255).

    Args:
        model: a trained grading model (softmax or regression head).
        image: the image exactly as the model sees it (e.g. Ben Graham processed).
        class_index: grade to explain; defaults to the predicted grade. Ignored
            for the regression head, whose single score is explained directly
            (heat = what pushes the score towards a higher grade).

    Returns:
        ``(heatmap, output)``: a 224x224 float array in [0, 1] and the model's
        output for the image (5 probabilities, or one regression score).
    """
    import tensorflow as tf

    x = tf.convert_to_tensor(np.asarray(image, dtype="float32")[None])
    with tf.GradientTape() as tape:
        feature_maps, output = _forward(model, x)
        tape.watch(feature_maps)
        if output.shape[-1] == 1:                       # regression head: one score
            score = output[:, 0]
        else:
            if class_index is None:
                class_index = int(tf.argmax(output[0]))
            score = output[:, class_index]
    grads = tape.gradient(score, feature_maps)          # d score / d feature map
    weights = tf.reduce_mean(grads, axis=(1, 2))        # one weight per channel
    cam = tf.nn.relu(tf.reduce_sum(feature_maps * weights[:, None, None, :], axis=-1))[0]
    cam = cam.numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    heatmap = cv2.resize(cam, (config.IMG_SIZE, config.IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return np.clip(heatmap, 0, 1), output.numpy()[0]


def overlay(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a heatmap (jet colours: blue = low, red = high) onto an RGB uint8 image."""
    colours = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    colours = cv2.cvtColor(colours, cv2.COLOR_BGR2RGB)
    blended = (1 - alpha) * np.asarray(image, dtype=np.float32) + alpha * colours
    return np.clip(blended, 0, 255).astype(np.uint8)
