from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import MVTecDataset
from src.model import build_model
from src.utils import (
    compute_anomaly_map,
    compute_metrics,
    compute_pixel_auroc,
    image_score_from_map,
    save_curve_plot,
    save_json,
    save_visualization,
    tensor_to_image,
    write_summary_markdown,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DefectFusion and generate heatmaps.")
    parser.add_argument("--data-root", type=str, default="data/mvtec")
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-vis", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="results")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)

    image_size = args.image_size or ckpt.get("image_size", 256)
    base_channels = ckpt.get("base_channels", 24)

    model = build_model(base_channels=base_channels).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dataset = MVTecDataset(
        data_root=args.data_root,
        category=args.category,
        split="test",
        image_size=image_size,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    out_root = Path(args.output_dir) / args.category
    vis_dir = out_root / "sample_heatmaps"
    vis_dir.mkdir(parents=True, exist_ok=True)

    labels = []
    scores = []
    pixel_labels = []
    pixel_scores = []

    saved = 0
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            rgb = batch["rgb"].to(device)
            edge = batch["edge"].to(device)
            texture = batch["texture"].to(device)
            mask = batch["mask"]
            label = int(batch["label"].item())
            defect_type = batch["defect_type"][0]
            path = Path(batch["path"][0])

            recon = model(rgb, edge, texture)
            rgb_np = tensor_to_image(rgb)
            recon_np = tensor_to_image(recon)
            from src.utils import compute_raw_anomaly_map, normalize_anomaly_map

            raw_anomaly_map = compute_raw_anomaly_map(rgb_np, recon_np)
            vis_anomaly_map = normalize_anomaly_map(raw_anomaly_map)

            image_score = image_score_from_map(raw_anomaly_map, top_percent=0.05)

            labels.append(label)
            scores.append(image_score)

            mask_np = mask.squeeze().numpy().astype(np.uint8)
            if label == 1:
                pixel_labels.append(mask_np.reshape(-1))
                pixel_scores.append(raw_anomaly_map.reshape(-1))

            subdir = vis_dir / defect_type
            subdir.mkdir(parents=True, exist_ok=True)

            title = f"{path.name} | true={label} | type={defect_type} | score={image_score:.4f}"

            save_visualization(
                rgb_np,
                recon_np,
                vis_anomaly_map,
                subdir / path.name,
                title=title,
)

    metrics = compute_metrics(labels, scores)
    if pixel_labels:
        px_labels = np.concatenate(pixel_labels)
        px_scores = np.concatenate(pixel_scores)
        metrics["pixel_auroc"] = compute_pixel_auroc(px_labels, px_scores)
    else:
        metrics["pixel_auroc"] = None

    if metrics.get("roc_curve"):
        roc = metrics["roc_curve"]
        save_curve_plot(np.array(roc["fpr"]), np.array(roc["tpr"]), "False Positive Rate", "True Positive Rate", f"ROC Curve - {args.category}", out_root / "roc_curve.png")
    if metrics.get("pr_curve"):
        pr = metrics["pr_curve"]
        save_curve_plot(np.array(pr["recall"]), np.array(pr["precision"]), "Recall", "Precision", f"PR Curve - {args.category}", out_root / "pr_curve.png")

    save_json(metrics, out_root / "metrics.json")
    write_summary_markdown(args.category, metrics, out_root / "summary.md")

    print("Evaluation complete.")
    print(f"Saved metrics to {out_root / 'metrics.json'}")
    print(f"Saved heatmaps to {vis_dir}")


if __name__ == "__main__":
    main()
