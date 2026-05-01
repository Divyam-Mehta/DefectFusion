from __future__ import annotations
import json
from pathlib import Path
from typing import Iterable
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from .preprocessing import make_edge_map, make_texture_map
def reconstruction_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(recon - target))
def tensor_to_image(x: torch.Tensor) -> np.ndarray:
    x = x.detach().cpu().clamp(0, 1).numpy()
    if x.ndim == 4:
        x = x[0]
    x = np.transpose(x, (1, 2, 0))
    x = (x * 255).astype(np.uint8)
    return x
def compute_raw_anomaly_map(
    rgb: np.ndarray,
    recon_rgb: np.ndarray,
    alpha: float = 0.6,
    beta: float = 0.2,
    gamma: float = 0.2,
) -> np.ndarray:
    rgb_f = rgb.astype(np.float32) / 255.0
    recon_f = recon_rgb.astype(np.float32) / 255.0

    rgb_err = np.mean(np.abs(rgb_f - recon_f), axis=2)

    edge_orig = make_edge_map(rgb)
    edge_recon = make_edge_map(recon_rgb)
    edge_err = np.abs(edge_orig - edge_recon)

    tex_orig = make_texture_map(rgb)
    tex_recon = make_texture_map(recon_rgb)
    tex_err = np.abs(tex_orig - tex_recon)

    anomaly_map = alpha * rgb_err + beta * edge_err + gamma * tex_err
    anomaly_map = cv2.GaussianBlur(anomaly_map, (0, 0), sigmaX=2.0)

    return anomaly_map.astype(np.float32)


def normalize_anomaly_map(anomaly_map: np.ndarray) -> np.ndarray:
    amap = anomaly_map.astype(np.float32)
    amap = amap - amap.min()

    if amap.max() > 0:
        amap = amap / amap.max()

    return amap.astype(np.float32)


def compute_anomaly_map(
    rgb: np.ndarray,
    recon_rgb: np.ndarray,
    alpha: float = 0.6,
    beta: float = 0.2,
    gamma: float = 0.2,
) -> np.ndarray:
    raw_map = compute_raw_anomaly_map(
        rgb,
        recon_rgb,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )
    return normalize_anomaly_map(raw_map)
def image_score_from_map(anomaly_map: np.ndarray, top_percent: float = 0.05) -> float:
    flat = anomaly_map.reshape(-1)
    k = max(1, int(len(flat) * top_percent))
    topk = np.partition(flat, -k)[-k:]
    return float(np.mean(topk))
def make_overlay(rgb: np.ndarray, anomaly_map: np.ndarray) -> np.ndarray:
    heat = (anomaly_map * 255).astype(np.uint8)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = (0.65 * rgb.astype(np.float32) + 0.35 * heat.astype(np.float32)).clip(0, 255).astype(np.uint8)
    return overlay
def save_visualization(rgb: np.ndarray, recon_rgb: np.ndarray, anomaly_map: np.ndarray, save_path: str | Path, title: str = "") -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    overlay = make_overlay(rgb, anomaly_map)
    fig = plt.figure(figsize=(12, 4))
    ax1 = fig.add_subplot(1, 4, 1)
    ax1.imshow(rgb)
    ax1.set_title("Input")
    ax1.axis("off")
    ax2 = fig.add_subplot(1, 4, 2)
    ax2.imshow(recon_rgb)
    ax2.set_title("Reconstruction")
    ax2.axis("off")
    ax3 = fig.add_subplot(1, 4, 3)
    ax3.imshow(anomaly_map, cmap="jet")
    ax3.set_title("Anomaly Heatmap")
    ax3.axis("off")
    ax4 = fig.add_subplot(1, 4, 4)
    ax4.imshow(overlay)
    ax4.set_title("Overlay")
    ax4.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
def save_curve_plot(x: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str, title: str, save_path: str | Path) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(5, 4))
    plt.plot(x, y)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
def compute_metrics(labels: list[int], scores: list[float]) -> dict:
    metrics = {}
    unique = set(labels)
    if len(unique) > 1:
        metrics["image_auroc"] = float(roc_auc_score(labels, scores))
        metrics["image_average_precision"] = float(average_precision_score(labels, scores))
        fpr, tpr, _ = roc_curve(labels, scores)
        precision, recall, _ = precision_recall_curve(labels, scores)
        metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        metrics["pr_curve"] = {"precision": precision.tolist(), "recall": recall.tolist()}
    else:
        metrics["image_auroc"] = None
        metrics["image_average_precision"] = None
    return metrics
def compute_pixel_auroc(pixel_labels: np.ndarray, pixel_scores: np.ndarray) -> float | None:
    if pixel_labels.size == 0:
        return None
    if np.unique(pixel_labels).size < 2:
        return None
    return float(roc_auc_score(pixel_labels, pixel_scores))
def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
def write_summary_markdown(category: str, metrics: dict, save_path: str | Path) -> None:
    lines = [
        f"# Results: {category}",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key, value in metrics.items():
        if isinstance(value, dict):
            continue
        lines.append(f"| {key} | {value if value is not None else 'N/A'} |")
    lines += [
        "",
        "## Generated artifacts",
        "",
        "- `roc_curve.png`",
        "- `pr_curve.png`",
        "- `sample_heatmaps/`",
        "",
    ]
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text("\n".join(lines), encoding="utf-8")