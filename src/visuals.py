import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import src.model as src_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "artifacts" / "ml100k_vs_ml1m"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def register_legacy_aliases():
    # Checkpoints were serialized with `model.SequenceRecommender` before code moved into `src/`.
    sys.modules.setdefault("model", src_model)


def load_cache(cache_path: Path):
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing cache file: {cache_path}")
    register_legacy_aliases()
    # Prefer loading weights-only to avoid executing arbitrary pickled objects
    try:
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    except TypeError:
        # Older PyTorch versions may not support `weights_only`; fall back to previous behavior
        import warnings

        warnings.warn(
            "torch.load does not support weights_only on this PyTorch. Falling back to previous behavior.",
            FutureWarning,
        )
        return torch.load(cache_path, map_location="cpu", weights_only=False)
    except Exception as e:
        # Weights-only load can fail if the checkpoint includes non-weight objects
        import warnings

        warnings.warn(
            f"Weights-only load failed ({e}). Falling back to full torch.load. "
            "Only do this for trusted files as it may execute arbitrary code.",
            UserWarning,
        )
        return torch.load(cache_path, map_location="cpu", weights_only=False)


def canonical_exp_name(res: dict, fallback_name: str):
    opt = str(res.get("opt", "")).upper().strip()
    lr = res.get("lr", None)
    if opt and lr is not None:
        return f"{opt}_lr{lr:g}"
    return fallback_name


def build_arch_df(cache: dict, dataset_name: str):
    rows = []
    for arch, res in cache.get("results_arch", {}).items():
        rows.append(
            {
                "Dataset": dataset_name,
                "Architecture": str(arch).upper(),
                "Top1": float(res.get("top1", 0.0)),
                "HR10": float(res.get("hr10", 0.0)),
            }
        )
    return pd.DataFrame(rows)


def build_opt_df(cache: dict, dataset_name: str):
    rows = []
    for exp_name, res in cache.get("results_opt", {}).items():
        rows.append(
            {
                "Dataset": dataset_name,
                "Experiment": canonical_exp_name(res, exp_name),
                "Optimizer": str(res.get("opt", "")).upper(),
                "LearningRate": float(res.get("lr", 0.0)) if res.get("lr", None) is not None else None,
                "Top1": float(res.get("top1", 0.0)),
                "HR10": float(res.get("hr10", 0.0)),
            }
        )
    return pd.DataFrame(rows)


def grouped_bar(ax, categories, left_vals, right_vals, left_label, right_label, title, ylabel):
    x = range(len(categories))
    width = 0.38
    ax.bar([i - width / 2 for i in x], left_vals, width=width, label=left_label)
    ax.bar([i + width / 2 for i in x], right_vals, width=width, label=right_label)
    ax.set_xticks(list(x))
    ax.set_xticklabels(categories, rotation=20)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def main():
    cache_1m = load_cache(PROJECT_ROOT / "artifacts" / "cache" / "training_cache.pt")
    cache_100k = load_cache(PROJECT_ROOT / "artifacts" / "cache" / "training_cache_ml100k.pt")

    arch_1m = build_arch_df(cache_1m, "ML-1M")
    arch_100k = build_arch_df(cache_100k, "ML-100K")
    arch_df = pd.concat([arch_1m, arch_100k], ignore_index=True)

    opt_1m = build_opt_df(cache_1m, "ML-1M")
    opt_100k = build_opt_df(cache_100k, "ML-100K")
    opt_df = pd.concat([opt_1m, opt_100k], ignore_index=True)

    arch_df.to_csv(OUT_DIR / "architecture_metrics_comparison.csv", index=False)
    opt_df.to_csv(OUT_DIR / "optimizer_metrics_comparison.csv", index=False)

    # 1) Architecture comparison charts
    architectures = sorted(set(arch_df["Architecture"].tolist()))
    top1_1m = [
        float(arch_df[(arch_df["Dataset"] == "ML-1M") & (arch_df["Architecture"] == a)]["Top1"].iloc[0])
        if not arch_df[(arch_df["Dataset"] == "ML-1M") & (arch_df["Architecture"] == a)].empty
        else 0.0
        for a in architectures
    ]
    top1_100k = [
        float(arch_df[(arch_df["Dataset"] == "ML-100K") & (arch_df["Architecture"] == a)]["Top1"].iloc[0])
        if not arch_df[(arch_df["Dataset"] == "ML-100K") & (arch_df["Architecture"] == a)].empty
        else 0.0
        for a in architectures
    ]
    hr10_1m = [
        float(arch_df[(arch_df["Dataset"] == "ML-1M") & (arch_df["Architecture"] == a)]["HR10"].iloc[0])
        if not arch_df[(arch_df["Dataset"] == "ML-1M") & (arch_df["Architecture"] == a)].empty
        else 0.0
        for a in architectures
    ]
    hr10_100k = [
        float(arch_df[(arch_df["Dataset"] == "ML-100K") & (arch_df["Architecture"] == a)]["HR10"].iloc[0])
        if not arch_df[(arch_df["Dataset"] == "ML-100K") & (arch_df["Architecture"] == a)].empty
        else 0.0
        for a in architectures
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    grouped_bar(
        axes[0],
        architectures,
        top1_100k,
        top1_1m,
        "ML-100K",
        "ML-1M",
        "Top-1 Accuracy theo kiến trúc",
        "Top-1 Accuracy",
    )
    grouped_bar(
        axes[1],
        architectures,
        hr10_100k,
        hr10_1m,
        "ML-100K",
        "ML-1M",
        "HR@10 theo kiến trúc",
        "HR@10",
    )
    fig.suptitle("So sánh theo chủ đề/thể loại - Giai đoạn Train (Architecture)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "architecture_comparison.png", dpi=150)
    plt.close(fig)

    # 2) Optimizer + LR comparison charts
    experiments = sorted(set(opt_df["Experiment"].tolist()))
    top1_opt_1m = [
        float(opt_df[(opt_df["Dataset"] == "ML-1M") & (opt_df["Experiment"] == e)]["Top1"].iloc[0])
        if not opt_df[(opt_df["Dataset"] == "ML-1M") & (opt_df["Experiment"] == e)].empty
        else 0.0
        for e in experiments
    ]
    top1_opt_100k = [
        float(opt_df[(opt_df["Dataset"] == "ML-100K") & (opt_df["Experiment"] == e)]["Top1"].iloc[0])
        if not opt_df[(opt_df["Dataset"] == "ML-100K") & (opt_df["Experiment"] == e)].empty
        else 0.0
        for e in experiments
    ]
    hr10_opt_1m = [
        float(opt_df[(opt_df["Dataset"] == "ML-1M") & (opt_df["Experiment"] == e)]["HR10"].iloc[0])
        if not opt_df[(opt_df["Dataset"] == "ML-1M") & (opt_df["Experiment"] == e)].empty
        else 0.0
        for e in experiments
    ]
    hr10_opt_100k = [
        float(opt_df[(opt_df["Dataset"] == "ML-100K") & (opt_df["Experiment"] == e)]["HR10"].iloc[0])
        if not opt_df[(opt_df["Dataset"] == "ML-100K") & (opt_df["Experiment"] == e)].empty
        else 0.0
        for e in experiments
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    grouped_bar(
        axes[0],
        experiments,
        top1_opt_100k,
        top1_opt_1m,
        "ML-100K",
        "ML-1M",
        "Top-1 Accuracy theo Optimizer/LR",
        "Top-1 Accuracy",
    )
    grouped_bar(
        axes[1],
        experiments,
        hr10_opt_100k,
        hr10_opt_1m,
        "ML-100K",
        "ML-1M",
        "HR@10 theo Optimizer/LR",
        "HR@10",
    )
    fig.suptitle("So sánh theo chủ đề/thể loại - Giai đoạn Optimize (Optimizer + LR)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "optimizer_comparison.png", dpi=150)
    plt.close(fig)

    # 3) Best-vs-best summary chart
    best_arch_100k = arch_100k.loc[arch_100k["HR10"].idxmax()]
    best_arch_1m = arch_1m.loc[arch_1m["HR10"].idxmax()]
    best_opt_100k = opt_100k.loc[opt_100k["HR10"].idxmax()]
    best_opt_1m = opt_1m.loc[opt_1m["HR10"].idxmax()]

    summary = pd.DataFrame(
        [
            {
                "Stage": "Sau train (best architecture)",
                "Top1_100K": best_arch_100k["Top1"],
                "Top1_1M": best_arch_1m["Top1"],
                "HR10_100K": best_arch_100k["HR10"],
                "HR10_1M": best_arch_1m["HR10"],
            },
            {
                "Stage": "Sau optimize (best optimizer)",
                "Top1_100K": best_opt_100k["Top1"],
                "Top1_1M": best_opt_1m["Top1"],
                "HR10_100K": best_opt_100k["HR10"],
                "HR10_1M": best_opt_1m["HR10"],
            },
        ]
    )
    summary.to_csv(OUT_DIR / "best_summary_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    grouped_bar(
        axes[0],
        summary["Stage"].tolist(),
        summary["Top1_100K"].tolist(),
        summary["Top1_1M"].tolist(),
        "ML-100K",
        "ML-1M",
        "Top-1 Accuracy (best vs best)",
        "Top-1 Accuracy",
    )
    grouped_bar(
        axes[1],
        summary["Stage"].tolist(),
        summary["HR10_100K"].tolist(),
        summary["HR10_1M"].tolist(),
        "ML-100K",
        "ML-1M",
        "HR@10 (best vs best)",
        "HR@10",
    )
    fig.suptitle("So sánh tổng hợp theo chủ đề/thể loại")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "best_summary_comparison.png", dpi=150)
    plt.close(fig)

    # 4) Validation loss curves
    def get_val_losses(cache: dict, key: str, name: str):
        # key is either 'results_arch' or 'results_opt'
        rows = {}
        for k, res in cache.get(key, {}).items():
            vals = res.get("val_losses") or res.get("val_loss") or []
            # coerce to list of floats
            try:
                vals = [float(v) for v in vals]
            except Exception:
                vals = []
            rows[str(k)] = vals
        return rows

    arch_losses_1m = get_val_losses(cache_1m, "results_arch", "ML-1M")
    arch_losses_100k = get_val_losses(cache_100k, "results_arch", "ML-100K")

    # Plot architecture validation-loss subplots
    architectures = sorted(set(list(arch_losses_1m.keys()) + list(arch_losses_100k.keys())))
    if architectures:
        n = len(architectures)
        ncols = min(3, n)
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
        for idx, arch in enumerate(architectures):
            r = idx // ncols
            c = idx % ncols
            ax = axes[r][c]
            v1 = arch_losses_1m.get(arch, [])
            v2 = arch_losses_100k.get(arch, [])
            if v1:
                ax.plot(range(1, len(v1) + 1), v1, label="ML-1M")
            if v2:
                ax.plot(range(1, len(v2) + 1), v2, label="ML-100K")
            ax.set_title(str(arch))
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Validation Loss")
            ax.grid(linestyle="--", alpha=0.4)
            ax.legend()
        # hide unused axes
        for i in range(n, nrows * ncols):
            r = i // ncols
            c = i % ncols
            axes[r][c].axis("off")
        fig.suptitle("Validation Loss per Architecture")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "arch_loss_curves.png", dpi=150)
        plt.close(fig)

    # Optimizer validation-loss curves
    opt_losses_1m = get_val_losses(cache_1m, "results_opt", "ML-1M")
    opt_losses_100k = get_val_losses(cache_100k, "results_opt", "ML-100K")
    experiments = sorted(set(list(opt_losses_1m.keys()) + list(opt_losses_100k.keys())))
    if experiments:
        n = len(experiments)
        ncols = min(3, n)
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
        for idx, exp in enumerate(experiments):
            r = idx // ncols
            c = idx % ncols
            ax = axes[r][c]
            v1 = opt_losses_1m.get(exp, [])
            v2 = opt_losses_100k.get(exp, [])
            if v1:
                ax.plot(range(1, len(v1) + 1), v1, label="ML-1M")
            if v2:
                ax.plot(range(1, len(v2) + 1), v2, label="ML-100K")
            ax.set_title(str(exp))
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Validation Loss")
            ax.grid(linestyle="--", alpha=0.4)
            ax.legend()
        for i in range(n, nrows * ncols):
            r = i // ncols
            c = i % ncols
            axes[r][c].axis("off")
        fig.suptitle("Validation Loss per Optimizer Experiment")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "opt_loss_curves.png", dpi=150)
        plt.close(fig)

    print(f"Saved charts and tables to: {OUT_DIR}")


if __name__ == "__main__":
    main()
