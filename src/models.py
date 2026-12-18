"""Model definitions for TrustLens DR (all built with the Keras Sequential API).

* ``build_augmentation()`` - shared training-only augmentation block
* ``MCDropout``            - dropout layer that can stay active at prediction time
* ``set_mc_dropout()``     - switch MC Dropout on/off for every such layer in a model
* ``build_baseline()``     - M1: CNN trained from scratch (lower bound)
* ``build_mobilenet()``    - M2: MobileNetV2 with ImageNet weights (lightweight)

Every model takes 224x224x3 images with raw pixel values 0-255 (as produced by
``data.make_dataset``) and does its own scaling inside, because each network
expects a different input range. Augmentation layers also live inside the
model, so they run during ``fit()`` and switch off automatically at prediction.
"""

import keras
from keras import layers

import config

INPUT_SHAPE = (config.IMG_SIZE, config.IMG_SIZE, 3)


# --------------------------------------------------------------------------
# Shared building blocks
# --------------------------------------------------------------------------
def build_augmentation(seed: int = config.SEED) -> keras.Sequential:
    """Random flips, rotation, zoom, brightness and contrast (training only).

    A retina has no fixed orientation, so flipping and rotating it gives new,
    realistic training images and reduces overfitting.
    """
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(config.AUG_ROTATION, fill_mode="constant", seed=seed),
        layers.RandomZoom(config.AUG_ZOOM, fill_mode="constant", seed=seed),
        layers.RandomBrightness(config.AUG_BRIGHTNESS, value_range=(0, 255), seed=seed),
        layers.RandomContrast(config.AUG_CONTRAST, seed=seed),
    ], name="augmentation")


@keras.saving.register_keras_serializable(package="trustlens")
class MCDropout(layers.Dropout):
    """Dropout that can stay switched on at prediction time (Monte Carlo Dropout).

    Calling ``model(x, training=True)`` would also switch on the augmentation
    layers and put BatchNormalization into training mode, which corrupts the
    predictions. This layer instead reads its own ``mc_active`` flag: when it
    is True only the dropout stays on, so repeated predictions of the same
    image differ and their spread measures the model's uncertainty.
    Ordinary predictions (flag False) stay deterministic.
    """

    def __init__(self, rate, **kwargs):
        super().__init__(rate, **kwargs)
        self.mc_active = False

    def call(self, inputs, training=None):
        """Apply dropout during training, or at any time while ``mc_active`` is set."""
        return super().call(inputs, training=bool(training) or self.mc_active)


def set_mc_dropout(model: keras.Model, active: bool) -> int:
    """Turn MC Dropout on or off in every ``MCDropout`` layer of ``model``.

    Keras compiles ``predict()`` into a graph the first time it runs, which
    freezes the flag's value at that moment; the cached graph is therefore
    cleared so the next ``predict()`` sees the new setting.

    Returns:
        The number of MCDropout layers changed (0 means the model has none).
    """
    changed = 0
    for layer in _all_layers(model):
        if isinstance(layer, MCDropout):
            layer.mc_active = active
            changed += 1
    model.predict_function = None          # force predict() to rebuild its graph
    return changed


def _all_layers(model):
    """Yield every layer, including those inside nested models."""
    for layer in model.layers:
        yield layer
        if hasattr(layer, "layers"):
            yield from _all_layers(layer)


def conv_block(filters: int, name: str) -> list:
    """Conv2D 3x3 -> BatchNormalization -> ReLU -> MaxPooling2D (halves the image size)."""
    return [
        layers.Conv2D(filters, 3, padding="same", name=f"{name}_conv"),
        layers.BatchNormalization(name=f"{name}_bn"),
        layers.ReLU(name=f"{name}_relu"),
        layers.MaxPooling2D(name=f"{name}_pool"),
    ]


# --------------------------------------------------------------------------
# M1: baseline CNN from scratch
# --------------------------------------------------------------------------
def build_baseline(num_classes: int = config.NUM_CLASSES) -> keras.Sequential:
    """M1: four convolution blocks trained from scratch.

    224 -> 112 -> 56 -> 28 -> 14 pixels while the filters grow 32 -> 256, then
    global average pooling, a small dense layer and a softmax over the grades.
    It shows how far the 3,662 images get without pretrained features.
    """
    hp = config.HYPERPARAMS["baseline"]
    return keras.Sequential([
        keras.Input(shape=INPUT_SHAPE, name="image"),
        build_augmentation(),
        layers.Rescaling(1.0 / 255, name="scale_0_1"),
        *conv_block(32, "block1"), *conv_block(64, "block2"),
        *conv_block(128, "block3"), *conv_block(256, "block4"),
        layers.GlobalAveragePooling2D(name="gap"),
        layers.Dropout(hp["dropout"], name="dropout"),
        layers.Dense(128, activation="relu", name="dense"),
        MCDropout(hp["mc_dropout"], name="mc_dropout"),
        layers.Dense(num_classes, activation="softmax", name="grade"),
    ], name="baseline_cnn")


# --------------------------------------------------------------------------
# M2: MobileNetV2 transfer learning
# --------------------------------------------------------------------------
def build_mobilenet(num_classes: int = config.NUM_CLASSES, weights: str = "imagenet") -> keras.Sequential:
    """M2: MobileNetV2 pretrained on ImageNet with a small new head.

    The backbone starts frozen (phase 1 of training trains only the head).
    MobileNetV2 expects pixels in [-1, 1]; the Rescaling layer does exactly
    what ``mobilenet_v2.preprocess_input`` does (x / 127.5 - 1) but, unlike a
    Lambda layer, it saves and converts to TFLite cleanly.

    Args:
        num_classes: number of output grades.
        weights: ``"imagenet"`` for transfer learning, ``None`` for tests.
    """
    base = keras.applications.MobileNetV2(include_top=False, weights=weights,
                                          input_shape=INPUT_SHAPE)
    base.trainable = False                  # phase 1: only the new head learns
    return keras.Sequential([
        keras.Input(shape=INPUT_SHAPE, name="image"),
        build_augmentation(),
        layers.Rescaling(1.0 / 127.5, offset=-1.0, name="scale_minus1_1"),
        base,
        layers.GlobalAveragePooling2D(name="gap"),
        layers.BatchNormalization(name="head_bn"),
        MCDropout(config.HYPERPARAMS["transfer_phase1"]["mc_dropout"], name="mc_dropout"),
        layers.Dense(num_classes, activation="softmax", name="grade"),
    ], name="mobilenet_v2")


def inference_model(model: keras.Model) -> keras.Sequential:
    """Return the same model without its augmentation block (shares the trained weights).

    Augmentation does nothing at prediction time, but its random operations
    stay in the exported graph and TensorFlow Lite cannot convert them, so
    exports (TFLite, demo app) use this stripped copy.
    """
    kept = [layer for layer in model.layers if layer.name != "augmentation"]
    return keras.Sequential([keras.Input(shape=INPUT_SHAPE, name="image"), *kept],
                            name=f"{model.name}_inference")


def get_backbone(model: keras.Model):
    """Return the pretrained backbone inside a transfer model (for fine-tuning and Grad-CAM)."""
    for layer in model.layers:
        if isinstance(layer, keras.Model) and layer.name != "augmentation":
            return layer
    raise ValueError(f"{model.name} has no pretrained backbone")


def count_params(model: keras.Model) -> dict:
    """Total, trainable and frozen parameter counts (reported for every run)."""
    trainable = sum(int(keras.ops.size(w)) for w in model.trainable_weights)
    total = model.count_params()
    return {"total": total, "trainable": trainable, "non_trainable": total - trainable}
