"""EfficientNet feature extraction with MobileNetV2 and hierarchical outputs."""
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2
from config import IMAGE_SIZE

MOBILENET_INPUT_SIZE = (224, 224)


def build_model(num_classes: int, num_plants: int, pretrained: bool = True):
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")
    if num_plants < 2:
        raise ValueError("num_plants must be at least 2.")

    inputs = layers.Input(shape=(*IMAGE_SIZE, 3), name="leaf_image")
    x = layers.RandomFlip("horizontal", name="random_flip")(inputs)
    x = layers.RandomRotation(0.08, name="random_rotation")(x)
    x = layers.RandomZoom(0.10, name="random_zoom")(x)
    x = layers.RandomContrast(0.10, name="random_contrast")(x)
    x = layers.RandomBrightness(0.12, name="random_brightness")(x)
    x = layers.RandomTranslation(0.05, 0.05, name="random_translation")(x)

    weights = "imagenet" if pretrained else None
    feature_extractor = EfficientNetB0(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights=weights,
        name="efficientnetb0",
    )
    feature_extractor.trainable = not pretrained
    features = feature_extractor(x)
    efficientnet_features = layers.GlobalAveragePooling2D(
        name="efficientnet_feature_pool"
    )(features)

    # Project EfficientNet's feature map into MobileNetV2's expected [-1, 1]
    # three-channel input space before the second backbone.
    features = layers.Conv2D(
        3, 1, activation="tanh", name="efficientnet_to_mobilenet_projection"
    )(features)
    features = layers.Resizing(
        *MOBILENET_INPUT_SIZE, name="mobilenet_feature_resize"
    )(features)

    classifier_backbone = MobileNetV2(
        input_shape=(*MOBILENET_INPUT_SIZE, 3),
        include_top=False,
        weights=weights,
        name="mobilenetv2_classifier",
    )
    classifier_backbone.trainable = not pretrained
    x = classifier_backbone(features)
    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    fused_features = layers.Concatenate(name="feature_fusion")(
        [efficientnet_features, x]
    )
    x = layers.Dense(512, activation="relu", name="classifier_dense")(
        fused_features
    )
    x = layers.Dropout(0.30, name="classifier_dropout")(x)
    class_probabilities = layers.Dense(
        num_classes, activation="softmax", name="class_probabilities"
    )(x)
    plant_features = layers.Dense(
        256, activation="relu", name="plant_classifier_dense"
    )(fused_features)
    plant_features = layers.Dropout(0.25, name="plant_classifier_dropout")(
        plant_features
    )
    plant_probabilities = layers.Dense(
        num_plants, activation="softmax", name="plant_probabilities"
    )(plant_features)
    model = models.Model(
        inputs,
        {
            "class_probabilities": class_probabilities,
            "plant_probabilities": plant_probabilities,
        },
        name="plant_disease_hierarchical_efficientnetb0_mobilenetv2",
    )
    return model, feature_extractor, classifier_backbone


def unfreeze_top_layers(base_model, trainable_layers=30, freeze_batch_norm=True):
    """Unfreeze upper convolutional layers while keeping BatchNorm frozen."""
    base_model.trainable = True
    for layer in base_model.layers[:-trainable_layers]:
        layer.trainable = False
    for layer in base_model.layers:
        if freeze_batch_norm and isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
