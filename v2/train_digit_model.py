#!/usr/bin/env python3
"""Train a stronger handwritten digit model for UDISE OCR.

Supports:
- MNIST
- EMNIST Digits (larger dataset)
- Combined MNIST + EMNIST Digits

Outputs:
- Keras model (.keras)
- Sidecar JSON config consumed by udise_ocr_pipeline.py / Tkinter app
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train handwritten digit CNN for UDISE OCR.")
    parser.add_argument(
        "--dataset",
        choices=["mnist", "emnist_digits", "mnist_plus_emnist"],
        default="mnist_plus_emnist",
        help="Training dataset selection.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=22,
        help="Max training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Mini-batch size.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Initial learning rate.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=28,
        help="Input image size. Keep 28 for compatibility.",
    )
    parser.add_argument(
        "--output-model",
        default="models/udise_digit_model_large.keras",
        help="Output Keras model path.",
    )
    parser.add_argument(
        "--digit-count",
        type=int,
        default=11,
        help="UDISE digit count stored in model config.",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        default=True,
        help="Store invert=true in model config (default: true).",
    )
    parser.add_argument(
        "--no-invert",
        dest="invert",
        action="store_false",
        help="Store invert=false in model config.",
    )
    parser.add_argument(
        "--use-morphology-cleaning",
        action="store_true",
        default=True,
        help="Store recommended morphology cleaning=true in model config (default: true).",
    )
    parser.add_argument(
        "--no-use-morphology-cleaning",
        dest="use_morphology_cleaning",
        action="store_false",
        help="Store morphology cleaning=false in model config.",
    )
    parser.add_argument(
        "--tfds-data-dir",
        default="",
        help="Optional TFDS data directory for EMNIST.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    return parser.parse_args()


def _load_mnist(tf) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    return x_train, y_train, x_test, y_test


def _load_emnist_digits(tf, tfds_data_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        import importlib_resources  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "Missing dependency: importlib-resources. Install with: "
            "pip install importlib-resources"
        ) from exc

    try:
        import tensorflow_datasets as tfds
    except Exception as exc:
        raise RuntimeError(
            "tensorflow-datasets is required for EMNIST. Install with: pip install tensorflow-datasets"
        ) from exc

    load_kwargs = {"as_supervised": True}
    if tfds_data_dir.strip():
        load_kwargs["data_dir"] = tfds_data_dir.strip()

    ds_train = tfds.load("emnist/digits", split="train", **load_kwargs)
    ds_test = tfds.load("emnist/digits", split="test", **load_kwargs)

    x_train, y_train = [], []
    for image, label in tfds.as_numpy(ds_train):
        x_train.append(image)
        y_train.append(label)
    x_test, y_test = [], []
    for image, label in tfds.as_numpy(ds_test):
        x_test.append(image)
        y_test.append(label)

    return (
        np.asarray(x_train, dtype=np.uint8).squeeze(-1),
        np.asarray(y_train, dtype=np.int64),
        np.asarray(x_test, dtype=np.uint8).squeeze(-1),
        np.asarray(y_test, dtype=np.int64),
    )


def load_dataset(name: str, tf, tfds_data_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if name == "mnist":
        return _load_mnist(tf)
    if name == "emnist_digits":
        return _load_emnist_digits(tf, tfds_data_dir)
    if name == "mnist_plus_emnist":
        mx_train, my_train, mx_test, my_test = _load_mnist(tf)
        ex_train, ey_train, ex_test, ey_test = _load_emnist_digits(tf, tfds_data_dir)
        x_train = np.concatenate([mx_train, ex_train], axis=0)
        y_train = np.concatenate([my_train, ey_train], axis=0)
        x_test = np.concatenate([mx_test, ex_test], axis=0)
        y_test = np.concatenate([my_test, ey_test], axis=0)
        return x_train, y_train, x_test, y_test
    raise ValueError(f"Unsupported dataset: {name}")


def _normalize_shape(x: np.ndarray, image_size: int, tf) -> np.ndarray:
    x = x.astype("float32") / 255.0
    x = np.expand_dims(x, axis=-1)  # [N,H,W,1]
    if x.shape[1] != image_size or x.shape[2] != image_size:
        x = tf.image.resize(x, [image_size, image_size], method="bilinear").numpy()
    return x


def make_model(tf, image_size: int, learning_rate: float):
    inputs = tf.keras.Input(shape=(image_size, image_size, 1), name="digit")
    aug = tf.keras.Sequential(
        [
            tf.keras.layers.RandomTranslation(height_factor=0.08, width_factor=0.08),
            tf.keras.layers.RandomRotation(factor=0.08),
            tf.keras.layers.RandomZoom(height_factor=(-0.15, 0.05), width_factor=(-0.15, 0.05)),
        ],
        name="augment",
    )

    x = aug(inputs)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Dropout(0.15)(x)

    x = tf.keras.layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)

    x = tf.keras.layers.Conv2D(128, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="udise_digit_large_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    args = parse_args()
    try:
        import tensorflow as tf
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow is required for training. Install with: pip install tensorflow"
        ) from exc

    tf.keras.utils.set_random_seed(args.seed)
    np.random.seed(args.seed)

    x_train, y_train, x_test, y_test = load_dataset(args.dataset, tf, args.tfds_data_dir)
    x_train = _normalize_shape(x_train, args.image_size, tf)
    x_test = _normalize_shape(x_test, args.image_size, tf)

    model = make_model(tf, args.image_size, args.learning_rate)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", mode="max", factor=0.4, patience=2, min_lr=1e-5),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

    out_model = Path(args.output_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_model)

    config: Dict[str, object] = {
        "framework": "keras",
        "image_size": int(args.image_size),
        "invert": bool(args.invert),
        "digit_count": int(args.digit_count),
        "use_morphology_cleaning": bool(args.use_morphology_cleaning),
        "dataset": args.dataset,
        "architecture": "large_augmented_cnn",
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "epochs_ran": int(len(history.history.get("loss", []))),
    }

    config_path = out_model.with_suffix(out_model.suffix + ".json")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("Training finished.")
    print(f"Saved model: {out_model}")
    print(f"Saved config: {config_path}")
    print(f"Test accuracy: {test_acc:.6f}")
    print(f"Test loss: {test_loss:.6f}")


if __name__ == "__main__":
    main()
