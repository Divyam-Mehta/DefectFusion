from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.model import build_model
from src.utils import compute_anomaly_map, image_score_from_map, make_overlay, tensor_to_image
from src.preprocessing import prepare_modalities

st.set_page_config(page_title="DefectFusion", layout="wide")
st.title("DefectFusion: anomaly-style defect detection")
st.write("Upload an image and generate a reconstruction-based anomaly heatmap.")

checkpoint_path = st.text_input("Checkpoint path", value="checkpoints/tile_best.pt")
image_size = st.number_input("Image size", min_value=64, max_value=512, value=256, step=32)

uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"])

@st.cache_resource
def load_model(ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(base_channels=ckpt.get("base_channels", 24)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, device

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
        model, device = load_model(checkpoint_path)

        rgb, edge, texture = prepare_modalities(image, image_size=int(image_size))
        rgb_t = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
        edge_t = torch.from_numpy(edge[None, None, ...]).float().to(device)
        texture_t = torch.from_numpy(texture[None, None, ...]).float().to(device)

        with torch.no_grad():
            recon = model(rgb_t, edge_t, texture_t)

        rgb_np = tensor_to_image(rgb_t)
        recon_np = tensor_to_image(recon)
        anomaly_map = compute_anomaly_map(rgb_np, recon_np)
        overlay = make_overlay(rgb_np, anomaly_map)
        score = image_score_from_map(anomaly_map, top_percent=0.05)

        c1, c2, c3, c4 = st.columns(4)
        c1.image(rgb_np, caption="Input", use_container_width=True)
        c2.image(recon_np, caption="Reconstruction", use_container_width=True)
        c3.image(anomaly_map, caption="Anomaly heatmap", use_container_width=True, clamp=True)
        c4.image(overlay, caption=f"Overlay | score={score:.4f}", use_container_width=True)
    except Exception as e:
        st.error(f"Failed to run inference: {e}")
