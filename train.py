"""Train and evaluate MLP (with handwriting augmentation), SVM, and KNN on MNIST."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import tensorflow as tf
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from tensorflow import keras

from utils.evaluation import (
    compute_classification_metrics,
    save_confusion_matrix_plot,
    save_metrics_json,
    save_model_comparison_plot,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


def load_mnist_data():
    """Load and normalize the official MNIST dataset from TensorFlow/Keras."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train_2d = x_train.astype(np.float32) / 255.0
    x_test_2d = x_test.astype(np.float32) / 255.0

    x_train_flat = x_train_2d.reshape(-1, 784)
    x_test_flat = x_test_2d.reshape(-1, 784)
    return x_train_2d, x_train_flat, y_train, x_test_2d, x_test_flat, y_test


def build_mlp_model(input_dim: int = 784, num_classes: int = 10) -> keras.Model:
    """Build a regularized Multi-Layer Perceptron robust to varied handwriting styles."""
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,), name="flattened_pixels"),
            keras.layers.Dense(768, activation="relu", name="dense_1"),
            keras.layers.BatchNormalization(name="bn_1"),
            keras.layers.Dropout(0.25, name="dropout_1"),
            keras.layers.Dense(384, activation="relu", name="dense_2"),
            keras.layers.BatchNormalization(name="bn_2"),
            keras.layers.Dropout(0.25, name="dropout_2"),
            keras.layers.Dense(192, activation="relu", name="dense_3"),
            keras.layers.BatchNormalization(name="bn_3"),
            keras.layers.Dropout(0.20, name="dropout_3"),
            keras.layers.Dense(num_classes, activation="softmax", name="output_probs"),
        ],
        name="mnist_mlp_classifier",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_augmented_train_dataset(
    x_train_2d: np.ndarray, y_train: np.ndarray, batch_size: int = 128
) -> tf.data.Dataset:
    """
    Create a tf.data pipeline that augments 75% of training batches with realistic
    handwriting variations (tilt, shift, scale, and stroke-thickness/contrast jitter)
    while keeping 25% clean MNIST samples.
    """
    spatial_aug = keras.Sequential(
        [
            keras.layers.RandomRotation(0.055, fill_mode="constant", fill_value=0.0),
            keras.layers.RandomTranslation(0.11, 0.11, fill_mode="constant", fill_value=0.0),
            keras.layers.RandomZoom((-0.14, 0.14), fill_mode="constant", fill_value=0.0),
        ],
        name="handwriting_augmentor",
    )

    def augment_batch(images_2d, labels):
        images_4d = tf.expand_dims(images_2d, axis=-1)

        def apply_distortions():
            aug = spatial_aug(images_4d, training=True)

            # Randomly thicken or thin strokes to generalize to fast/messy pen input.
            mode = tf.random.uniform([], 0.0, 1.0)
            dilated = tf.nn.max_pool2d(aug, ksize=2, strides=1, padding="SAME")
            eroded = -tf.nn.max_pool2d(-aug, ksize=2, strides=1, padding="SAME")

            aug = tf.cond(
                mode < 0.30,
                lambda: 0.65 * aug + 0.35 * dilated,
                lambda: tf.cond(
                    mode < 0.55,
                    lambda: 0.70 * aug + 0.30 * eroded,
                    lambda: aug,
                ),
            )

            # Random stroke gamma/contrast jitter
            gamma = tf.random.uniform([], 0.78, 1.22)
            aug = tf.pow(tf.clip_by_value(aug, 0.0, 1.0), gamma)
            return tf.clip_by_value(aug, 0.0, 1.0)

        # Keep 25% of batches clean so canonical MNIST sharpness stays high.
        use_aug = tf.random.uniform([], 0.0, 1.0) < 0.75
        out_4d = tf.cond(use_aug, apply_distortions, lambda: images_4d)
        out_flat = tf.reshape(out_4d, (-1, 784))
        return out_flat, labels

    ds = tf.data.Dataset.from_tensor_slices((x_train_2d, y_train))
    ds = ds.shuffle(buffer_size=len(x_train_2d), seed=42, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.map(augment_batch, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def evaluate_messy_stress_test(model: keras.Model, x_test_2d: np.ndarray, y_test: np.ndarray) -> float:
    """Measure MLP accuracy on rotated/shifted/thinned MNIST test digits as a robustness check."""
    stress_aug = keras.Sequential(
        [
            keras.layers.RandomRotation(0.05, fill_mode="constant", fill_value=0.0, seed=123),
            keras.layers.RandomTranslation(0.10, 0.10, fill_mode="constant", fill_value=0.0, seed=123),
            keras.layers.RandomZoom((-0.12, 0.12), fill_mode="constant", fill_value=0.0, seed=123),
        ]
    )
    x_4d = tf.expand_dims(tf.convert_to_tensor(x_test_2d), axis=-1)
    distorted_4d = stress_aug(x_4d, training=True)
    distorted_flat = tf.reshape(distorted_4d, (-1, 784)).numpy()
    probs = model.predict(distorted_flat, batch_size=512, verbose=0)
    preds = np.argmax(probs, axis=1)
    return float(np.mean(preds == y_test))


def train_and_evaluate() -> None:
    """Train MLP, SVM, and KNN on MNIST, evaluate on test set, and save artifacts."""
    tf.keras.utils.set_random_seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading official MNIST dataset via TensorFlow/Keras...")
    x_train_2d, x_train_flat, y_train, x_test_2d, x_test_flat, y_test = load_mnist_data()
    print(f"Dataset loaded: train={x_train_flat.shape}, test={x_test_flat.shape}")

    # Hold out 6,000 clean training images for validation
    val_count = 6000
    x_tr_2d, x_val_flat = x_train_2d[:-val_count], x_train_flat[-val_count:]
    y_tr, y_val = y_train[:-val_count], y_train[-val_count:]

    # 1. Train & Evaluate Primary MLP Model (with handwriting augmentation)
    print("\n[1/3] Training MLP (Multi-Layer Perceptron with handwriting augmentation)...")
    train_ds = build_augmented_train_dataset(x_tr_2d, y_tr, batch_size=128)
    mlp = build_mlp_model()
    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy", factor=0.5, patience=3, min_lr=1e-5, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=7, restore_best_weights=True, verbose=1
        ),
    ]

    t0 = time.perf_counter()
    history = mlp.fit(
        train_ds,
        epochs=40,
        validation_data=(x_val_flat, y_val),
        callbacks=callbacks,
        verbose=2,
    )
    mlp_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    mlp_probs = mlp.predict(x_test_flat, batch_size=512, verbose=0)
    mlp_preds = np.argmax(mlp_probs, axis=1)
    mlp_eval_time = time.perf_counter() - t0

    stress_acc = evaluate_messy_stress_test(mlp, x_test_2d, y_test)
    print(f"MLP Messy/Distorted MNIST Stress-Test Accuracy: {stress_acc * 100:.2f}%")

    mlp_path = MODELS_DIR / "mlp_model.keras"
    mlp.save(mlp_path)
    print(f"Saved MLP model -> {mlp_path}")

    mlp_metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=mlp_preds,
        model_name="MLP",
        train_time_seconds=mlp_train_time,
        eval_time_seconds=mlp_eval_time,
        description=(
            "Multi-Layer Perceptron (784 -> 768 -> 384 -> 192 -> 10) "
            "with BatchNorm, Dropout & handwriting augmentation"
        ),
    )

    # 2. Train & Evaluate SVM Baseline
    print("\n[2/3] Training SVM (PCA-80 + RBF Kernel)...")
    svm_pipeline = Pipeline(
        [
            ("pca", PCA(n_components=80, random_state=42)),
            ("svc", SVC(kernel="rbf", C=5.0, gamma="scale", cache_size=1000, random_state=42)),
        ]
    )

    t0 = time.perf_counter()
    svm_pipeline.fit(x_train_flat, y_train)
    svm_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    svm_preds = svm_pipeline.predict(x_test_flat)
    svm_eval_time = time.perf_counter() - t0

    svm_path = MODELS_DIR / "svm_model.pkl"
    joblib.dump(svm_pipeline, svm_path, compress=3)
    print(f"Saved SVM model -> {svm_path}")

    svm_metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=svm_preds,
        model_name="SVM",
        train_time_seconds=svm_train_time,
        eval_time_seconds=svm_eval_time,
        description="Support Vector Machine with PCA (80 components) and RBF kernel (C=5.0)",
    )

    # 3. Train & Evaluate KNN Baseline
    print("\n[3/3] Training KNN (k=3, distance-weighted)...")
    knn = KNeighborsClassifier(n_neighbors=3, weights="distance", n_jobs=-1)

    t0 = time.perf_counter()
    knn.fit(x_train_flat, y_train)
    knn_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    knn_preds = knn.predict(x_test_flat)
    knn_eval_time = time.perf_counter() - t0

    knn_path = MODELS_DIR / "knn_model.pkl"
    joblib.dump(knn, knn_path, compress=3)
    print(f"Saved KNN model -> {knn_path}")

    knn_metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=knn_preds,
        model_name="KNN",
        train_time_seconds=knn_train_time,
        eval_time_seconds=knn_eval_time,
        description="K-Nearest Neighbors (k=3, Euclidean distance weighting)",
    )

    models_summary = {
        "mlp": mlp_metrics,
        "svm": svm_metrics,
        "knn": knn_metrics,
    }

    cm_path = RESULTS_DIR / "confusion_matrix.png"
    cmp_path = RESULTS_DIR / "model_comparison.png"
    metrics_path = RESULTS_DIR / "metrics.json"

    save_confusion_matrix_plot(np.array(mlp_metrics["confusion_matrix"]), cm_path)
    save_model_comparison_plot(models_summary, cmp_path)

    full_payload = {
        "dataset": {
            "name": "MNIST",
            "train_samples": int(x_train_flat.shape[0]),
            "test_samples": int(x_test_flat.shape[0]),
            "image_shape": [28, 28],
            "num_classes": 10,
        },
        "primary_model": "mlp",
        "mlp_training": {
            "epochs_completed": len(history.history["loss"]),
            "final_train_accuracy": round(float(history.history["accuracy"][-1]), 4),
            "final_val_accuracy": round(float(history.history["val_accuracy"][-1]), 4),
            "messy_stress_test_accuracy": round(stress_acc, 4),
        },
        "models": models_summary,
    }
    save_metrics_json(full_payload, metrics_path)

    print("\n=== Evaluation Summary on MNIST Test Set (10,000 images) ===")
    print(f"{'Model':<8} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
    print("-" * 52)
    for key in ("mlp", "svm", "knn"):
        m = models_summary[key]
        print(
            f"{m['name']:<8} "
            f"{m['accuracy'] * 100:>9.2f}% "
            f"{m['precision'] * 100:>9.2f}% "
            f"{m['recall'] * 100:>9.2f}% "
            f"{m['f1_score'] * 100:>9.2f}%"
        )
    print(f"\nSaved metrics -> {metrics_path}")
    print(f"Saved confusion matrix -> {cm_path}")
    print(f"Saved model comparison -> {cmp_path}")


if __name__ == "__main__":
    train_and_evaluate()
