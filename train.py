from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, random_split

from src.ad_dataset import MVTecADDataset
from src.ad_model import build_model
from src.ad_utils import reconstruction_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Train DefectFusion-AD on a single MVTec category.")
    parser.add_argument("--data-root", type=str, default="data/mvtec")
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    return parser.parse_args()


def run_epoch(model, loader, optimizer, device, train: bool):
    model.train(train)
    running_loss = 0.0
    num_samples = 0
    for batch in loader:
        rgb = batch["rgb"].to(device)
        edge = batch["edge"].to(device)
        texture = batch["texture"].to(device)

        with torch.set_grad_enabled(train):
            recon = model(rgb, edge, texture)
            loss = reconstruction_loss(recon, rgb)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        bs = rgb.size(0)
        running_loss += loss.item() * bs
        num_samples += bs
    return running_loss / max(1, num_samples)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    full_dataset = MVTecADDataset(
        data_root=args.data_root,
        category=args.category,
        split="train",
        image_size=args.image_size,
        max_samples=args.max_train_samples,
    )

    n_total = len(full_dataset)
    n_val = max(1, int(0.1 * n_total))
    n_train = max(1, n_total - n_val)
    train_dataset, val_dataset = random_split(full_dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_model(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.category}_best.pt"

    best_val_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device, train=True)
        val_loss = run_epoch(model, val_loader, optimizer, device, train=False)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        print(f"Epoch {epoch:03d}/{args.epochs} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "category": args.category,
                    "image_size": args.image_size,
                    "base_channels": args.base_channels,
                    "best_val_loss": best_val_loss,
                    "history": history,
                },
                ckpt_path,
            )
            print(f"Saved best checkpoint to {ckpt_path}")

    print("Training completed.")
    print(f"Best checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
