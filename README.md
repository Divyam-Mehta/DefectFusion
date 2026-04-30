# DefectFusion

**DefectFusion** is a computer vision project for **anomaly-style defect detection** with **heatmap visualizations** on a **real industrial dataset**.

It uses a **multi-branch autoencoder** that fuses:
- **RGB appearance**
- **Edge structure**
- **Texture irregularity**

We are using **MVTec AD**, one of the most widely used real-world anomaly detection benchmarks for industrial inspection.

---

## Project overview

### Task
Train on **normal-only** images and detect anomalies at test time using **reconstruction error maps**.

### Dataset
This repo is designed for **MVTec AD**.

Dataset layout:

```text
mvtec_anomaly_detection/
├── bottle/
├── cable/
├── capsule/
├── carpet/
├── grid/
├── hazelnut/
├── leather/
├── metal_nut/
├── pill/
├── screw/
├── tile/
├── toothbrush/
├── transistor/
├── wood/
└── zipper/
```

The model trains on:

```text
/data/mvtec/metal_nut/train/good/*.png
```

and evaluates on:

```text
/data/mvtec/metal_nut/test/*/*.png
/data/mvtec/metal_nut/ground_truth/*/*.png
```

---

## Architecture

```text
RGB image ─────┐
               ├── RGB encoder ─────┐
Edge map ──────┤                     │
               ├── Edge encoder ────┼── Attention fusion bottleneck ── Decoder ── Reconstruction
Texture map ───┤                     │
               └── Texture encoder ─┘

Anomaly map = weighted combination of:
- RGB reconstruction error
- edge reconstruction error
- texture reconstruction error
```

---

## Quick start

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Download MVTec AD Dataset

Place it here:

```text
data/mvtec/
```

### 3) Train on one category

Example using the **metal_nut** category:

```bash
python train.py --data-root data/mvtec --category metal_nut --epochs 20 --batch-size 16 --image-size 256
```

### 4) Evaluate and generate heatmaps

```bash
python evaluate.py --data-root data/mvtec --category tile --checkpoint checkpoints/tile_best.pt --image-size 256 --save-vis 20
```

This will save:

```text
results/tile/metrics.json
results/tile/roc_curve.png
results/tile/pr_curve.png
results/tile/sample_heatmaps/*.png
results/tile/summary.md
```

### 5) Predict on one image

```bash
python predict.py --image data/mvtec/metal_nut/test/<type>/<image>.png --checkpoint checkpoints/metal_nut_best.pt --image-size 256 --output results/prediction_matal_nut.png
```

### 6) Launch the demo app

```bash
streamlit run app.py
```

---

## Example outputs

The following examples show reconstruction-based anomaly heatmaps generated on the **MVTec AD metal_nut** category. Each visualization includes the original image, model reconstruction, anomaly heatmap and heatmap overlay.

### Sample 1:

![Metal nut anomaly heatmap sample 1](results/metal_nut/sample_heatmaps/0001_001.png)

### Sample 2:

![Metal nut anomaly heatmap sample 2](results/metal_nut/sample_heatmaps/0005_005.png)

### Sample 3:

![Metal nut anomaly heatmap sample 3](results/metal_nut/sample_heatmaps/0011_011.png)

---

## Repository structure

```text
DefectFusion-AD/
├── app.py
├── train.py
├── evaluate.py
├── predict.py
├── requirements.txt
├── README.md
├── docs/
│   └── mvtec_setup.md
├── data/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   ├── utils.py
│   └── preprocessing.py
├── scripts/
│   └── make_github_gallery.py
├── results/
├── checkpoints/
└── tests/
    └── test_model_forward.py
```

---

## License

MIT
