from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.model import build_model
from src.utils import compute_anomaly_map, image_score_from_map, save_visualization, tensor_to_image
from src.preprocessing import prepare_modalities


def parse_args():
    parser = argparse.ArgumentParser(description="Run anomaly prediction on a single image.")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--output", type=str, default="results/prediction.png")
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

    rgb, edge, texture = prepare_modalities(args.image, image_size=image_size)
    rgb_t = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    edge_t = torch.from_numpy(edge[None, None, ...]).float().to(device)
    texture_t = torch.from_numpy(texture[None, None, ...]).float().to(device)

    with torch.no_grad():
        recon = model(rgb_t, edge_t, texture_t)

    rgb_np = tensor_to_image(rgb_t)
    recon_np = tensor_to_image(recon)
    anomaly_map = compute_anomaly_map(rgb_np, recon_np)
    score = image_score_from_map(anomaly_map, top_percent=0.05)
    save_visualization(rgb_np, recon_np, anomaly_map, args.output, title=f"score={score:.4f}")

    print(f"Saved prediction visualization to {args.output}")
    print(f"Anomaly score: {score:.4f}")


if __name__ == "__main__":
    main()
