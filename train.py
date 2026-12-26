"""Read house-number digits: a pretrained MobileNetV2 against a small network trained from scratch."""
import argparse
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras import Sequential, callbacks, layers, optimizers

URL = "https://huggingface.co/datasets/ufldl-stanford/svhn/resolve/main/cropped_digits/{}-00000-of-00001.parquet"
SEED = 42


def load(split, count):
    df = pd.read_parquet(URL.format(split)).sample(count, random_state=SEED)
    images = np.stack([np.asarray(Image.open(io.BytesIO(row["bytes"])).convert("RGB")) for row in df["image"]])
    return images.astype("float32"), df["label"].to_numpy()


def augmentation():
    # No flips: a mirrored digit is a different shape.
    return Sequential([
        layers.RandomRotation(0.03), layers.RandomZoom(0.1), layers.RandomTranslation(0.08, 0.08),
    ])


def small_cnn():
    model = Sequential([layers.Input((32, 32, 3)), augmentation(), layers.Rescaling(1 / 255)])
    for filters in (32, 64, 128):
        for _ in range(2):
            model.add(layers.Conv2D(filters, 3, padding="same", use_bias=False))
            model.add(layers.BatchNormalization())
            model.add(layers.ReLU())
        model.add(layers.MaxPooling2D())
        model.add(layers.Dropout(0.25))
    for layer in (layers.GlobalAveragePooling2D(), layers.Dropout(0.4), layers.Dense(10, activation="softmax")):
        model.add(layer)
    return model


def mobilenet():
    base = tf.keras.applications.MobileNetV2(include_top=False, input_shape=(96, 96, 3), pooling="avg")
    base.trainable = False
    model = Sequential([
        layers.Input((32, 32, 3)), augmentation(), layers.Resizing(96, 96),
        layers.Rescaling(1 / 127.5, offset=-1),  # MobileNetV2 expects -1 to 1, not 0 to 1
        base, layers.Dropout(0.3), layers.Dense(10, activation="softmax"),
    ])
    return model, base


def fit(model, data, epochs, rate):
    x, xv, y, yv = data
    model.compile(optimizers.Adam(rate), "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x, y, validation_data=(xv, yv), epochs=epochs, batch_size=64, verbose=2, callbacks=[
        callbacks.EarlyStopping("val_loss", patience=6, restore_best_weights=True),
        callbacks.ReduceLROnPlateau("val_loss", factor=0.3, patience=2),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["cnn", "mobilenet"], default="cnn")
    parser.add_argument("--train", type=int, default=20_000)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)

    images, labels = load("train", args.train)
    data = train_test_split(images, labels, test_size=0.2, random_state=SEED, stratify=labels)
    if args.model == "cnn":
        model = small_cnn()
        fit(model, data, args.epochs, 1e-3)
    else:
        model, base = mobilenet()
        fit(model, data, 5, 1e-3)
        base.trainable = True
        for layer in base.layers:
            # Batch statistics stay as pretrained while the filters adapt.
            layer.trainable = not isinstance(layer, layers.BatchNormalization)
        fit(model, data, args.epochs, 1e-4)

    x_test, y_test = load("test", 26_032)
    predicted = model.predict(x_test, batch_size=256, verbose=0).argmax(1)
    result = {
        "accuracy": round(accuracy_score(y_test, predicted), 4),
        "macro_f1": round(classification_report(y_test, predicted, output_dict=True)["macro avg"]["f1-score"], 4),
        "parameters": model.count_params(), "training_images": len(data[0]), "test_images": len(y_test),
    }
    print(result)
    with open(f"results-{args.model}.json", "w") as f:
        json.dump(result, f, indent=2)

    share = confusion_matrix(y_test, predicted, normalize="true") * 100
    fig, ax = plt.subplots(figsize=(7, 6.4))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=100)
    for i in range(10):
        for j in range(10):
            if share[i, j] >= 0.5:
                ax.text(j, i, f"{share[i, j]:.0f}", ha="center", va="center", color="white" if share[i, j] > 50 else "black")
    ax.set(xticks=range(10), yticks=range(10), xlabel="Digit the model read", ylabel="Real digit",
           title=f"Share of each digit read as each answer (%), accuracy {result['accuracy']:.1%}")
    fig.tight_layout()
    fig.savefig(f"confusion-{args.model}.png", dpi=150)


if __name__ == "__main__":
    main()
