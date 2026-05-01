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

### Sample 1: Normal / Good

![Metal nut anomaly heatmap sample 1](results/metal_nut/sample_heatmaps/good/000.png)

### Sample 2: Bent

![Metal nut anomaly heatmap sample 2](results/metal_nut/sample_heatmaps/bent/021.png)

### Sample 3: Color

![Metal nut anomaly heatmap sample 3](results/metal_nut/sample_heatmaps/color/003.png)

### Sample 4: Scratch

![Metal nut anomaly heatmap sample 3](results/metal_nut/sample_heatmaps/scratch/018.png)

---

## Results and Observation

<table>
  <tr>
    <td align="center">
      <img src="results/metal_nut/pr_curve.png" alt="PR Curve" width="420"/>
      <br>
      <b>PR Curve</b>
    </td>
    <td align="center">
      <img src="results/metal_nut/roc_curve.png" alt="ROC Curve" width="420"/>
      <br>
      <b>ROC Curve</b>
    </td>
  </tr>
</table>

| Metric | Value |
|---|---:|
| image_auroc | 0.3563049853372434 |
| image_average_precision | 0.7155337842678483 |
| pixel_auroc | 0.7424105089708196 |


The current baseline shows mixed performance on the `metal_nut` category. The image-level AUROC of approximately **0.36** indicates that the model is weak at ranking defective images above normal images. In other words, the image-level anomaly score is not yet reliable for classification.

However, the pixel-level AUROC of approximately **0.74** suggests that the generated heatmaps still provide moderate localization ability. This means that although the model does not consistently assign higher anomaly scores to defective images, the heatmaps can still highlight some visually suspicious regions.

One reason for this behavior is that `metal_nut` is a challenging category in MVTec AD. The images contain metallic reflections, lighting variations, normal surface texture changes, small defects and geometric shape variations. Since the current method is based on reconstruction error, the model may sometimes reconstruct defective regions too well which reduces the anomaly signal. At the same time, it may reconstruct some normal regions poorly due to harmless lighting or reflection changes and increases the anomaly score for normal images.

Therefore, this project should be viewed as a baseline multi-branch reconstruction approach. Stronger image-level anomaly ranking would require improved scoring, feature-based anomaly detection or pretrained backbone representations.

---

## Repository structure

```text
DefectFusion/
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
