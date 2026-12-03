"""Shared code for the CIFAR-10 project.

Every notebook imports this file so that all trainings use:
  * exactly the same train / validation / test split (fixed seed),
  * the same training rules from the project brief:
      - many epochs + early stopping on the validation loss,
      - the best model (lowest validation loss) saved to disk,
      - the training history saved to disk,
      - the model configuration saved next to the weights,
  * the same plotting style.

Models take RAW images as input (pixel values 0-255, shape 32x32x3).
Each model does its own preprocessing with a first Rescaling layer, so that
every saved model can be evaluated with the same x_test.
"""

import json
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import keras
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------------------- #
# Constants and paths
# --------------------------------------------------------------------------- #
SEED = 42
VAL_SIZE = 5000          # images taken from the official training set for validation
MAX_EPOCHS = 200         # "very large" number of epochs: early stopping decides when to stop

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
RESULTS_DIR = OUTPUTS / "results"   # history.json + config.json per run (in git)
MODELS_DIR = OUTPUTS / "models"     # best_model .keras files (Google Drive, not git)
FIGURES_DIR = OUTPUTS / "figures"   # plots for the slides


def set_seed(seed=SEED):
    """Make runs as reproducible as possible (Python, NumPy and TensorFlow seeds)."""
    keras.utils.set_random_seed(seed)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_cifar10(val_size=VAL_SIZE, seed=SEED):
    """Load CIFAR-10 and split it into train / validation / test.

    * Test set  : the official 10,000 test images (never used during training).
    * Validation: `val_size` images taken from the official 50,000 training images,
                  stratified so every class keeps the same proportion.
    * Train     : the remaining 45,000 images.

    Returns uint8 images (0-255) and integer labels 0..9:
        (x_train, y_train), (x_val, y_val), (x_test, y_test)
    """
    (x_full, y_full), (x_test, y_test) = keras.datasets.cifar10.load_data()
    y_full, y_test = y_full.ravel(), y_test.ravel()   # (N, 1) -> (N,)

    x_train, x_val, y_train, y_val = train_test_split(
        x_full, y_full, test_size=val_size, stratify=y_full, random_state=seed)
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


# --------------------------------------------------------------------------- #
# Training helpers
# --------------------------------------------------------------------------- #
def model_path(run_name):
    return MODELS_DIR / f"{run_name}.keras"


def get_callbacks(run_name, patience=10):
    """Callbacks used by every training.

    * EarlyStopping   : stop when the validation loss has not improved for
                        `patience` epochs, and put back the best weights.
    * ModelCheckpoint : save the model each time the validation loss reaches a
                        new minimum -> the file always holds the best model.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(model_path(run_name), monitor="val_loss",
                                        save_best_only=True, verbose=0),
    ]


class Timer:
    """`with Timer() as t: ...` then `t.seconds` gives the elapsed time."""

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.start


def save_run(run_name, model, history, config, train_seconds=None):
    """Save the training history and configuration of a run.

    The best model itself is already saved by the ModelCheckpoint callback.
    `history` is the object returned by model.fit(); `config` is a dict with the
    choices made for this run (architecture, optimizer, learning rate, ...).
    """
    run_dir = RESULTS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    best_epoch = int(np.argmin(hist["val_loss"]))   # 0-based index

    full_config = {
        "run_name": run_name,
        **config,
        "total_params": int(model.count_params()),
        "trainable_params": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        "epochs_trained": len(hist["loss"]),
        "best_epoch": best_epoch + 1,                # 1-based for humans
        "best_val_loss": hist["val_loss"][best_epoch],
        "best_val_accuracy": hist["val_accuracy"][best_epoch],
        "train_seconds": None if train_seconds is None else round(train_seconds, 1),
        "model_file": str(model_path(run_name).relative_to(ROOT)).replace("\\", "/"),
    }
    with open(run_dir / "history.json", "w") as f:
        json.dump(hist, f, indent=1)
    with open(run_dir / "config.json", "w") as f:
        json.dump(full_config, f, indent=2)
    print(f"Saved {run_name}: best epoch {full_config['best_epoch']}/"
          f"{full_config['epochs_trained']}, val_loss={full_config['best_val_loss']:.4f}, "
          f"val_acc={full_config['best_val_accuracy']:.4f}")
    return full_config


def load_history(run_name):
    with open(RESULTS_DIR / run_name / "history.json") as f:
        return json.load(f)


def load_config(run_name):
    with open(RESULTS_DIR / run_name / "config.json") as f:
        return json.load(f)


def load_model(run_name):
    """Load the best saved model of a run (needs outputs/models/<run>.keras).

    Models trained on a Colab GPU are saved with XLA compilation switched on. Running them with XLA
    on a CPU gave wrong predictions (Run 3: 68 % instead of 87 % validation accuracy), so we
    recompile without XLA. This only changes how predictions are computed, not the weights.
    """
    model = keras.models.load_model(model_path(run_name))
    model.compile(loss="sparse_categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
    return model


def list_runs():
    """Names of all runs that have saved results, sorted."""
    if not RESULTS_DIR.exists():
        return []
    return sorted(p.name for p in RESULTS_DIR.iterdir() if (p / "history.json").exists())


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def save_figure(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


def plot_history(history, title, save_as=None):
    """Training curves: loss and accuracy, train vs validation.

    The dashed vertical line marks the best epoch (lowest validation loss),
    i.e. the model that is kept by early stopping / checkpointing.
    `history` can be the dict from load_history() or a keras History object.
    """
    h = history.history if hasattr(history, "history") else history
    epochs = np.arange(1, len(h["loss"]) + 1)
    best = int(np.argmin(h["val_loss"])) + 1

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, label in [(axes[0], "loss", "Loss (cross-entropy)"),
                              (axes[1], "accuracy", "Accuracy")]:
        ax.plot(epochs, h[metric], label="train")
        ax.plot(epochs, h[f"val_{metric}"], label="validation")
        ax.axvline(best, color="grey", linestyle="--", linewidth=1,
                   label=f"best epoch ({best})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    if save_as:
        save_figure(fig, save_as)
    plt.show()
    return fig


def show_images(images, labels, title=None, preds=None, n_cols=10, save_as=None):
    """Grid of images with their true label (and predicted label if given).

    Wrong predictions are written in red.
    """
    n = len(images)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.6 * n_cols, 1.9 * n_rows))
    for i, ax in enumerate(np.atleast_1d(axes).ravel()):
        ax.axis("off")
        if i >= n:
            continue
        ax.imshow(images[i])
        text = CLASS_NAMES[labels[i]]
        color = "black"
        if preds is not None:
            text = f"true: {CLASS_NAMES[labels[i]]}\npred: {CLASS_NAMES[preds[i]]}"
            color = "green" if preds[i] == labels[i] else "red"
        ax.set_title(text, fontsize=8, color=color)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if save_as:
        save_figure(fig, save_as)
    plt.show()
    return fig
