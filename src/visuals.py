import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import src.model as src_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "artifacts" / "ml1m"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def register_legacy_aliases():
    # Checkpoints were serialized with `model.SequenceRecommender` before code moved into `src/`.
    sys.modules.setdefault("model", src_model)


def load_cache(cache_path: Path):
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing cache file: {cache_path}")
    register_legacy_aliases()
    try:
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(cache_path, map_location="cpu", weights_only=False)
    except Exception:
        return torch.load(cache_path, map_location="cpu", weights_only=False)


def metric_value(cache: dict, key: str):
    metrics = cache.get("metrics", {}) if isinstance(cache, dict) else {}
    value = metrics.get(key, 0.0)
    try:
        return float(value)
    except Exception:
        return 0.0


def plot_metrics(top1: float, hr10: float):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    labels = ["Top-1 Accuracy", "HR@10"]
    values = [top1, hr10]
    ax.bar(labels, values, color=["#2E86AB", "#4E9F3D"])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Metric Value")
    ax.set_title("ML-1M Evaluation Metrics")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "metrics.png", dpi=150)
    plt.close(fig)


def plot_loss_curves(train_losses, val_losses):
    if not train_losses and not val_losses:
        return
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    if train_losses:
        ax.plot(range(1, len(train_losses) + 1), train_losses, label="Train Loss")
    if val_losses:
        ax.plot(range(1, len(val_losses) + 1), val_losses, label="Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("ML-1M Training Curve")
    ax.grid(linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "loss_curve.png", dpi=150)
    plt.close(fig)


def main():
    cache = load_cache(PROJECT_ROOT / "artifacts" / "models" / "sequence_model_ml1m.pt")
    top1 = metric_value(cache, "top1")
    hr10 = metric_value(cache, "hr10")
    config = cache.get("config", {}) if isinstance(cache, dict) else {}

    summary = pd.DataFrame(
        [
            {
                "dataset": "ml-1m",
                "top1": top1,
                "hr10": hr10,
                "rnn_type": config.get("rnn_type", ""),
                "optimizer": config.get("optimizer", ""),
                "lr": config.get("lr", ""),
                "epochs": config.get("epochs", ""),
                "max_seq_len": config.get("max_seq_len", ""),
                "seed": config.get("seed", ""),
                "batch_size": config.get("batch_size", ""),
            }
        ]
    )
    summary.to_csv(OUT_DIR / "summary.csv", index=False)

    plot_metrics(top1, hr10)
    plot_loss_curves(cache.get("train_losses", []), cache.get("val_losses", []))

    print(f"Saved visuals to: {OUT_DIR}")


if __name__ == "__main__":
    main()
